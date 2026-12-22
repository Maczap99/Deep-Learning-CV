import argparse
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import timm
import torch
import torch.nn.functional as F
from peft import PeftModel
from PIL import Image
from timm.data import create_transform, resolve_model_data_config
from torch.utils.data import DataLoader, Dataset

repo_ordner = Path(__file__).resolve().parent.parent

# Vortrainierter ViT, feste Version
CHECKPOINT_ID = "timm/vit_base_patch16_224.augreg_in21k_ft_in1k"
CHECKPOINT_REVISION = "2ec9fb3d7bb664aac471ac44582c94d18de33780"

# Bestes LoRA-Modell aus Station 1
TEACHER_ORDNER = repo_ordner / "models/lora/rang_16/lernrate_0.0001/epoche_8"

# Student Modelle
STUDENT_MODELL = "vit_tiny_patch16_224.augreg_in21k_ft_in1k"
STUDENT_REVISION = "7d3afdd0cf93ad84d986eb2d6bcc5812ebd0b106"
STUDENTEN = {
    "tiny": (STUDENT_MODELL, STUDENT_REVISION),
    "small": ("vit_small_patch16_224.augreg_in21k_ft_in1k", "7e2c55630205e1266030f18370f4c6ed1a514b52"),
}

# Seeds für die Hauptläufe, Seed 1 nur für Vorversuche
HAUPT_SEEDS = (32427, 32051, 32339)
SEED = 1
EPOCHEN = 12
LERNRATEN = (0.0001, 0.00003, 0.0003)
WEIGHT_DECAY = 0.01

# Standardwerte für Knowledge Distillation
TEMPERATUR = 4.0
ALPHA_LABELS = 0.5
KD_LERNRATE = 0.00003

# Jeweils (Temperatur, alpha)
KD_REIHE = ((2, 0.5), (8, 0.5), (4, 0.25), (4, 0.75))
batchgroesse = 8

# Feste Nummer pro Obstklasse
KLASSEN_ZU_LABELS = {
    "Orange": 0,
    "Mandarine": 1,
    "Clementine": 2,
    "Apfel": 3,
    "Pfirsich": 4,
    "Nektarine": 5,
    "Birne": 6,
    "Banane": 7,
}


# Lädt ein Bild erst, wenn es gebraucht wird
class BildDataset(Dataset):
    def __init__(self, bildpfade, labels, vorverarbeitung):
        if len(bildpfade) != len(labels):
            raise ValueError(
                f"{len(bildpfade)} Bildpfade, aber {len(labels)} Labels."
            )
        self.bildpfade = bildpfade
        self.labels = labels
        self.vorverarbeitung = vorverarbeitung

    def __len__(self):
        return len(self.bildpfade)

    def __getitem__(self, index):
        with Image.open(self.bildpfade[index]) as bild:
            bild_tensor = self.vorverarbeitung(bild.convert("RGB"))
        return bild_tensor, self.labels[index]


def vereinheitliche_vorverarbeitung(config):
    # Für den Vergleich Listen in Tupel umwandeln
    return {
        schluessel: tuple(wert) if isinstance(wert, list) else wert
        for schluessel, wert in config.items()
    }


def lade_teacher(geraet):
    # Teacher mit Vorverarbeitung laden
    gespeichert = torch.load(
        TEACHER_ORDNER / "trainingsstand.pt",
        map_location="cpu",
        weights_only=True,
    )

    # Abbrechen, wenn es der falsche Teacher ist
    if gespeichert.get("checkpoint_id") != CHECKPOINT_ID:
        raise RuntimeError("Falscher Checkpoint.")
    if gespeichert.get("checkpoint_revision") != CHECKPOINT_REVISION:
        raise RuntimeError("Falsche Modellrevision.")
    if gespeichert.get("epoche") != 8 or gespeichert.get("lora_rang") != 16:
        raise RuntimeError("Teacher braucht Rang 16 und Epoche 8.")
    if gespeichert.get("klassen_zu_labels") != KLASSEN_ZU_LABELS:
        raise RuntimeError("Klassenbelegung im Teacher weicht ab.")

    teacher = timm.create_model(
        "vit_base_patch16_224.augreg_in21k_ft_in1k",
        pretrained=True,
        pretrained_cfg_overlay={
            "hf_hub_id": f"{CHECKPOINT_ID}@{CHECKPOINT_REVISION}",
        },
    )

    # Kopf für 8 Klassen anlegen, dann LoRA laden
    teacher.reset_classifier(num_classes=len(KLASSEN_ZU_LABELS))
    teacher = PeftModel.from_pretrained(teacher, TEACHER_ORDNER, is_trainable=False)
    vorverarbeitung_config = vereinheitliche_vorverarbeitung(resolve_model_data_config(teacher))
    if vorverarbeitung_config != vereinheitliche_vorverarbeitung(gespeichert["vorverarbeitung"]):
        raise RuntimeError("Falsche Vorverarbeitung für den Teacher.")
    vorverarbeitung = create_transform(**vorverarbeitung_config, is_training=False)
    teacher = teacher.to(geraet)

    # Teacher lernt nicht mehr mit
    for parameter in teacher.parameters():
        parameter.requires_grad = False
    teacher.eval()
    return teacher, vorverarbeitung


def erstelle_trainingsloader(dataset, seed):

    # Gleicher Seed, damit A und B die gleiche Bildreihenfolge haben
    zufallsgenerator = torch.Generator()
    zufallsgenerator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batchgroesse,
        shuffle=True,
        generator=zufallsgenerator,
    )


def lade_studenten(seed, geraet, groesse="tiny"):
    modell, revision = STUDENTEN[groesse]
    student_a = timm.create_model(
        f"hf-hub:timm/{modell}@{revision}",
        pretrained=True,
    )

    # Fester Seed, damit der Kopf immer gleich startet
    torch.manual_seed(seed)
    student_a.reset_classifier(num_classes=len(KLASSEN_ZU_LABELS))

    # B startet mit den gleichen Gewichten wie A
    student_b = timm.create_model(
        modell,
        pretrained=False,
        num_classes=len(KLASSEN_ZU_LABELS),
    )
    student_b.load_state_dict(student_a.state_dict(), strict=True)
    return student_a.to(geraet), student_b.to(geraet)


verlustfunktion_a = torch.nn.CrossEntropyLoss()


def berechne_verlust_b(
    student_logits, teacher, bilder, labels, temperatur=TEMPERATUR, alpha_labels=ALPHA_LABELS
):
    # Gibt Gesamtverlust, Labelverlust und KD-Verlust zurück
    labelverlust = verlustfunktion_a(student_logits, labels)
    with torch.no_grad():
        teacher_logits = teacher(bilder)
        teacher_verteilung = F.softmax(teacher_logits / temperatur, dim=1)

    student_log_verteilung = F.log_softmax(student_logits / temperatur, dim=1)
    
    # T^2 gleicht die kleineren Gradienten bei hoher Temperatur aus
    kd_verlust = temperatur ** 2 * F.kl_div(
        student_log_verteilung, teacher_verteilung, reduction="batchmean"
    )
    gesamtverlust = alpha_labels * labelverlust + (1 - alpha_labels) * kd_verlust
    return gesamtverlust, labelverlust, kd_verlust


def trainiere_epoche(
    student, teacher, dataloader, optimierer, geraet, temperatur=TEMPERATUR, alpha_labels=ALPHA_LABELS
):
    student.train()
    trainingsverlust_summe = labelverlust_summe = kd_verlust_summe = 0.0
    training_richtig = training_anzahl = 0

    for bilder, labels in dataloader:
        bilder = bilder.to(geraet)
        labels = labels.to(geraet)
        optimierer.zero_grad(set_to_none=True)
        logits = student(bilder)
        anzahl = labels.size(0)

        # A lernt nur mit Labels, B auch vom Teacher
        if teacher is None:
            labelverlust = verlustfunktion_a(logits, labels)
            verlust = labelverlust
        else:
            verlust, labelverlust, kd_verlust = berechne_verlust_b(
                logits, teacher, bilder, labels, temperatur, alpha_labels
            )
            kd_verlust_summe += kd_verlust.item() * anzahl
        if not torch.isfinite(verlust):
            raise RuntimeError(f"Ungültiger Trainingsverlust: {verlust.item()}")
        verlust.backward()
        optimierer.step()

        # Mal Bildanzahl, weil der letzte Batch kleiner ist
        trainingsverlust_summe += verlust.item() * anzahl
        labelverlust_summe += labelverlust.item() * anzahl
        training_richtig += (logits.argmax(dim=1) == labels).sum().item()
        training_anzahl += anzahl

    return {
        "trainingsverlust": trainingsverlust_summe / training_anzahl,
        "labelverlust": labelverlust_summe / training_anzahl,
        "kd_verlust": kd_verlust_summe / training_anzahl if teacher is not None else None,
        "training_richtige_vorhersagen": training_richtig,
        "training_anzahl": training_anzahl,
        "trainingstrefferquote": training_richtig / training_anzahl,
    }


def validiere_student(student, dataloader, geraet):
    # A und B mit den echten Labels bewerten
    student.eval()
    validierungsverlust_summe = 0.0
    validierung_richtig = validierung_anzahl = 0
    with torch.no_grad():
        for bilder, labels in dataloader:
            bilder = bilder.to(geraet)
            labels = labels.to(geraet)
            logits = student(bilder)
            verlust = verlustfunktion_a(logits, labels)
            if not torch.isfinite(verlust):
                raise RuntimeError(f"Ungültiger Validierungsverlust: {verlust.item()}")
            validierungsverlust_summe += verlust.item() * labels.size(0)
            validierung_richtig += (logits.argmax(dim=1) == labels).sum().item()
            validierung_anzahl += labels.size(0)
    return {
        "validierungsverlust": validierungsverlust_summe / validierung_anzahl,
        "validierung_richtige_vorhersagen": validierung_richtig,
        "validierung_anzahl": validierung_anzahl,
        "validierungstrefferquote": validierung_richtig / validierung_anzahl,
    }


def trainiere_varianten(
    lernrate, seed, teacher, trainings_dataset, validierungs_dataloader, geraet, geraetename, lauf_id,
    *, kd_profil=None, hauptlauf=None,
):
    # Trainiert A und B, bei der KD-Reihe nur B
    groesse = hauptlauf or "tiny"
    modell, revision = STUDENTEN[groesse]
    ausgabeordner = repo_ordner / "models" / "station2"
    if hauptlauf:
        ausgabeordner = ausgabeordner / groesse
    student_a, student_b = lade_studenten(seed, geraet, groesse)
    vorverarbeitung_config = vereinheitliche_vorverarbeitung(resolve_model_data_config(student_a))
    if vorverarbeitung_config != vereinheitliche_vorverarbeitung(resolve_model_data_config(teacher)):
        raise RuntimeError("Bildvorverarbeitung von Student und Teacher weicht ab.")

    if kd_profil is None:
        temperatur, alpha_labels = TEMPERATUR, ALPHA_LABELS
        varianten = (("A", student_a, None), ("B", student_b, teacher))
    else:
        temperatur, alpha_labels = kd_profil
        lauf_id = f"{lauf_id}_t_{temperatur:g}_alpha_labels_{alpha_labels:g}"
        varianten = (("B", student_b, teacher),)
        del student_a

    lernrate_text = format(Decimal(str(lernrate)), "f")
    for variante, student, lehrer in varianten:

        # Loader und Optimierer für jede Variante neu anlegen
        loader = erstelle_trainingsloader(trainings_dataset, seed)
        optimierer = torch.optim.AdamW(student.parameters(), lr=lernrate, weight_decay=WEIGHT_DECAY)
        laufordner = (
            ausgabeordner / variante
            / f"seed_{seed}" / f"lernrate_{lernrate_text}" / lauf_id
        )
        laufordner.mkdir(parents=True, exist_ok=False)
        print(f"ViT-{groesse} | Seed {seed} | Variante {variante} | {laufordner}")
        torch.manual_seed(seed)
        bester_verlust = float("inf")
        beste_epoche = 0
        for epoche in range(1, EPOCHEN + 1):
            print(f"{lauf_id} | Lernrate {lernrate_text} | Variante {variante} | Epoche {epoche}/{EPOCHEN}")
            epoche_start = time.perf_counter()
            werte = trainiere_epoche(student, lehrer, loader, optimierer, geraet, temperatur, alpha_labels)
            werte.update(validiere_student(student, validierungs_dataloader, geraet))
            laufzeit = time.perf_counter() - epoche_start

            # Beste Epoche merken, bei Gliechstand die frühere
            if werte["validierungsverlust"] < bester_verlust:
                bester_verlust = werte["validierungsverlust"]
                beste_epoche = epoche

            # Gewichte, Einstellungen und Ergebnisse sammeln
            stand = {
                "lauf_id": lauf_id,
                "variante": variante,
                "epoche": epoche,
                "beste_epoche_bisher": beste_epoche,
                "seed": seed,
                "lernrate": lernrate,
                "batchgroesse": batchgroesse,
                "weight_decay": WEIGHT_DECAY,
                "temperatur": temperatur if lehrer is not None else None,
                "alpha_labels": alpha_labels if lehrer is not None else None,
                "student_modell": modell,
                "student_revision": revision,
                "teacher_ordner": (
                    TEACHER_ORDNER.relative_to(repo_ordner).as_posix()
                    if lehrer is not None else None
                ),
                "geraetename": geraetename,
                "rocm_version": torch.version.hip,
                "torch_version": str(torch.__version__),
                "klassen_zu_labels": KLASSEN_ZU_LABELS,
                "vorverarbeitung": vorverarbeitung_config,
                "modell_state_dict": student.state_dict(),
                "optimizer_state_dict": optimierer.state_dict(),
                "laufzeit_sekunden": laufzeit,
                **werte,
            }
            ergebnis = (
                f"Variante {variante} | Epoche {epoche}/{EPOCHEN} | Seed {seed} | Lernrate {lernrate_text}\n"
                f"Trainingsverlust: {werte['trainingsverlust']:.8f}\n"
                f"Label-CE: {werte['labelverlust']:.8f}\n"
                f"Training Top-1: {werte['training_richtige_vorhersagen']}/{werte['training_anzahl']}\n"
                f"Validierungs-CE: {werte['validierungsverlust']:.8f}\n"
                f"Validierung Top-1: {werte['validierung_richtige_vorhersagen']}/{werte['validierung_anzahl']}\n"
                f"Beste Epoche bisher: {beste_epoche}\n"
                f"Laufzeit: {laufzeit:.2f} s\n"
            )
            if lehrer is not None:
                ergebnis += f"Temperatur: {temperatur:g}\nAlpha (Labels): {alpha_labels:g}\n"
                ergebnis += f"KD-Term (mit T²): {werte['kd_verlust']:.8f}\n"

            # Nur fertige Epochen speichern
            with TemporaryDirectory(dir=laufordner) as temp_ordner:
                ausgabe = Path(temp_ordner) / f"epoche_{epoche}"
                ausgabe.mkdir()
                torch.save(stand, ausgabe / "trainingsstand.pt")
                (ausgabe / "ergebnis.txt").write_text(ergebnis, encoding="utf-8")
                ausgabe.rename(laufordner / ausgabe.name)
            print(ergebnis.rstrip())


if __name__ == "__main__":
    # Auswählen was trainiert wird, sonst Lernratensuche
    parser = argparse.ArgumentParser(description="Trainiert die ViT-Students für Station 2.")
    modus = parser.add_mutually_exclusive_group()
    modus.add_argument("--small", dest="hauptlauf", action="store_const", const="small",
                       help="Drei ViT-Small-Paare mit und ohne KD trainieren.")
    modus.add_argument("--tiny", dest="hauptlauf", action="store_const", const="tiny",
                       help="Drei ViT-Tiny-Hauptpaare mit und ohne KD trainieren.")
    modus.add_argument(
        "--kd-reihe", action="store_true",
        help="Nur die vier neuen KD-Läufe mit Seed 1 und Lernrate 0.00003 starten.",
    )
    argumente = parser.parse_args()

    # Läuft nur mit AMD-Karte und ROCm
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("Keine GPU mit ROCm verfügbar.")
    geraete_index = next(
        (index for index in range(torch.cuda.device_count())
         if "RX 6700 XT" in torch.cuda.get_device_name(index)),
        torch.cuda.current_device(),
    )
    geraet = torch.device(f"cuda:{geraete_index}")
    geraetename = torch.cuda.get_device_name(geraete_index).rstrip("\x00")
    print(f"Modellgerät: {geraetename} (ROCm)")

    # Trainingsbilder aus der Liste holen und nach Klasse sortieren
    training_zeilen = (
        repo_ordner / "configs" / "training.txt"
    ).read_text(encoding="utf-8").splitlines()
    bildpfade_pro_klasse = {klasse: [] for klasse in KLASSEN_ZU_LABELS}
    for zeile in training_zeilen:
        klasse = Path(zeile).parent.name
        if klasse in KLASSEN_ZU_LABELS:
            bildpfad = repo_ordner / zeile
            if bildpfad not in bildpfade_pro_klasse[klasse]:
                bildpfade_pro_klasse[klasse].append(bildpfad)

    fehlende_klassen = [
        klasse
        for klasse, bildpfade in bildpfade_pro_klasse.items()
        if not bildpfade
    ]
    if fehlende_klassen:
        raise ValueError(
            f"Trainingsbilder fehlen für {fehlende_klassen}"
        )

    # Klassen abwechselnd einreihen
    bildpfade = []
    labels = []
    for bild_index in range(max(map(len, bildpfade_pro_klasse.values()))):
        for klasse, label in KLASSEN_ZU_LABELS.items():
            if bild_index < len(bildpfade_pro_klasse[klasse]):
                bildpfade.append(bildpfade_pro_klasse[klasse][bild_index])
                labels.append(label)

    # Das Gleiche für die Validierung
    validierung_zeilen = (
        repo_ordner / "configs" / "validierung.txt"
    ).read_text(encoding="utf-8").splitlines()
    validierungspfade_pro_klasse = {klasse: [] for klasse in KLASSEN_ZU_LABELS}
    for zeile in validierung_zeilen:
        klasse = Path(zeile).parent.name
        if klasse in KLASSEN_ZU_LABELS:
            bildpfad = repo_ordner / zeile
            if bildpfad not in validierungspfade_pro_klasse[klasse]:
                validierungspfade_pro_klasse[klasse].append(bildpfad)

    fehlende_validierungsklassen = [
        klasse
        for klasse, bildpfade in validierungspfade_pro_klasse.items()
        if not bildpfade
    ]
    if fehlende_validierungsklassen:
        raise ValueError(
            f"Validierungsbilder fehlen für {fehlende_validierungsklassen}"
        )

    validierung_bildpfade = []
    validierung_labels = []
    for bild_index in range(max(map(len, validierungspfade_pro_klasse.values()))):
        for klasse, label in KLASSEN_ZU_LABELS.items():
            if bild_index < len(validierungspfade_pro_klasse[klasse]):
                validierung_bildpfade.append(
                    validierungspfade_pro_klasse[klasse][bild_index]
                )
                validierung_labels.append(label)

    teacher, vorverarbeitung = lade_teacher(geraet)
    trainings_dataset = BildDataset(bildpfade, labels, vorverarbeitung)
    validierungs_dataset = BildDataset(
        validierung_bildpfade,
        validierung_labels,
        vorverarbeitung,
    )
    validierungs_dataloader = DataLoader(
        validierungs_dataset,
        batch_size=batchgroesse,
        shuffle=False,
    )

    lauf_id = datetime.now().strftime("lauf_%Y%m%d_%H%M%S_%f")

    # Gewählte Läufe starten
    if argumente.hauptlauf:
        for seed in HAUPT_SEEDS:
            trainiere_varianten(
                KD_LERNRATE, seed, teacher, trainings_dataset, validierungs_dataloader,
                geraet, geraetename, lauf_id, hauptlauf=argumente.hauptlauf,
            )
    elif argumente.kd_reihe:
        for kd_profil in KD_REIHE:
            trainiere_varianten(
                KD_LERNRATE, SEED, teacher, trainings_dataset, validierungs_dataloader,
                geraet, geraetename, lauf_id, kd_profil=kd_profil,
            )
    else:
        for lernrate in LERNRATEN:
            trainiere_varianten(
                lernrate, SEED, teacher, trainings_dataset, validierungs_dataloader,
                geraet, geraetename, lauf_id,
            )
