# Deep Learning for Computer Vision

Projekt von Marvin Petschulat und Jan Albeck  
HSBI, Master Informatik, WS 2026/27, Prof. Dr.-Ing. Jan Rexilius

Klassifizierung von Obst mit Vision Transformern.
Wir nutzen 8 Klassen: Orange, Mandarine, Clementine, Apfel, Pfirsich, Nektarine, Birne, Banane

## Termine

- Station 1 (Adaptation): 26.11.2026
- Station 2 (Compression): 24.12.2026
- Station 3 (Generalization): 28.01.2027

## Datensatz

Fruits-360:

- 35713 Bilder Training
- 6309 Validierung
- 13982 Test

Externe Bilder, nur zum Testen ab Station 2:

- 350 Bilder aus Fruits-262
- 50 Bilder aus dem Peach Cultivars Dataset

Die Bilder sind nicht im Repo, sie müssen in den Ordner Assets rein.

## Dateien in src

| Datei | Station | Zweck |
| --- | --- | --- |
| main.py | 1 | Linear Probing |
| training_linear_probing.py | 1 | ViT-B/16, nur der Kopf wird trainiert |
| training_lora.py | 1 | ViT-B/16 mit LoRA |
| training_cnn.py | 1 | ResNet-18, nur der Kopf wird trainiert |
| auswertung.py | 1 | vergleicht die drei besten Modelle auf Validierung und Test |
| training_student.py | 2 | trainiert kleinere ViTs (Tiny und Small) mit und ohne Knowledge Distillation |

## Station 1 - ADAPTATION

- Auswahl eines geeigneten Datensatzes
- ViT: linear probingTraining einer selbst gewählten ViT-Architekturauf eigenen Daten (nur Kopf nachtrainieren)
- ViT: LoRALow-Rank Adaptation mit unterschiedlichen Parametern
- CNN: Training einer CNN -Architektur
- Vergleich der Modelle
- Diskutieren Sie Ihre Ergebnisse

## Station 2 - COMPRESSION

- Nutzen Sie Knowledge Distillationum ein ViT-Modell zu komprimieren.
- Verwenden Sie das Modell aus Station 1 als Teacher.
- Wählen Sie eine deutlich kleinere ViT-Architektur als Student.
- Trainieren Sie den Student mit und ohne Knowledge Distillation.
- Vergleich Sie Ihre Modelle–auch mit Ergebnissen aus Station 1.
- Diskutieren Sie Ihre Ergebnisse

## Station 3 - FROM VISION TOVISION-LANGUAGE

- Vergleichen Sie unterschiedliche Architekturen
  - CNN
  - ViT
  - CLIP (Contrastive Language-Image Pre-training)
- Vergleichen Sie Ihre Ergebnisse mit denen aus Station 1 und Station 2
- Diskutieren Sie Ihre Ergebnisse
