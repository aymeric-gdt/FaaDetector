# FaaDetector 🥱

> Un projet un peu troll qui détecte les parties du visage avec YOLOv8 et qui sort un FAAAAAAAAAAAAAAH quand tu ouvre la bouche.

---

## Crédits

Le détecteur de parties faciales repose sur le projet [yolo-face-parts-detector](https://github.com/ignaciohrdz/yolo-face-parts-detector) d'**Ignacio Hernández Montilla** (2023).

Il entraîne YOLOv8 pour détecter séparément les yeux, le nez, la bouche et les sourcils — sans landmarks classiques qui plantent dès qu'une partie du visage est ocultée ou trop proche de la caméra.

---

## Ce qu'on a ajouté

On a branché le modèle sur de l'inférence **OpenVINO** pour faire tourner tout ça sur les iGPU Intel (Lunar Lake, Arc, etc.) et sur CPU multi-core quand le GPU fait la tronche.

### Nouveau dossier : `yolo-face-parts-detector/openvino_inference/`

| Fichier | Description |
|---------|-------------|
| `export_model.py` | Exporte le `.pt` YOLOv8 vers le format OpenVINO IR (`.xml` + `.bin`) |
| `run_openvino.py` | Inférence OpenVINO avec **webcam temps réel** ou batch sur un dossier d'images |
| `requirements.txt` | Dépendances pour la partie OpenVINO |

### Fonctionnalités bonus (totalement sérieuses)

- **Ratio bouche** : affiche `r=hauteur/largeur` sur la détection `mouth`. Quand tu bailles, la bouche s'allonge verticalement — le ratio grimpe.
- **Trigger hysteresis** : si `r > 0.9`, le fichier `sound/faaah.mp3` se joue. Mais pas en boucle : il faut que le ratio repasse sous le seuil pour "réarmer" le trigger. Science du FAAAAAAAAAAAAAAAAAAAH.
- **Double compatibilité** : `GPU` (Intel) ou `CPU` si le driver GPU fait des siennes.

---

## Installation rapide

```bash
# Dépendances OpenVINO
pip install openvino>=2024.0.0 openvino-dev>=2024.0.0

# Si tu veux le son (non-bloquant)
# ffplay (ffmpeg) ou mpg123 doit être dispo dans le PATH
```

## Usage

### 1. Exporter le modèle

```bash
python yolo-face-parts-detector/openvino_inference/export_model.py \
    -m yolo-face-parts-detector/models/yolov8n.pt
```

Génère `yolov8n_openvino_model/` à côté du `.pt`.

### 2. Webcam + mode troll

```bash
python yolo-face-parts-detector/openvino_inference/run_openvino.py \
    -m yolo-face-parts-detector/models/yolov8n_openvino_model/ \
    --webcam --device CPU
```

Appuie sur **q** pour quitter. Bailles fort. Écoute.

### 3. Batch sur images

```bash
python yolo-face-parts-detector/openvino_inference/run_openvino.py \
    -m yolo-face-parts-detector/models/yolov8n_openvino_model/ \
    -p mouth_dataset/yawn/ \
    -o runs/reports_yawn \
    --device CPU
```

---

## Architecture du dépôt

```
FaaDetector/
├── mouth_dataset/                    # Dataset de bouches (yawn vs no_yawn)
├── sound/
│   └── faaah.mp3                     # Le son du trigger
├── yolo-face-parts-detector/         # Projet original (Ignacio Hernández Montilla)
│   ├── models/                       # YOLOv8n/s/m .pt
│   ├── EDA/
│   ├── utils.py
│   ├── run.py                        # Inférence originale PyTorch
│   ├── train.py
│   └── openvino_inference/           # ⭐ Notre ajout
│       ├── export_model.py
│       ├── run_openvino.py
│       ├── requirements.txt
│       └── README.md
└── README.md                         # Vous êtes ici
```

---

## Disclaimer

Ce projet est à moitié sérieux, à moitié expérimental. L'objectif initial était juste d'accélérer l'inférence YOLO sur Intel iGPU. Le son de baillement et le ratio de bouche sont des features "parce que c'est drôle". Ne l'utilisez pas en production médicale pour diagnostiquer votre sommeil.

---

## Auteurs du fork / extension OpenVINO

- Extension OpenVINO, webcam temps réel, trigger sonore : contrib mainteneur actuel
- Modèle YOLOv8 face-parts original : **Ignacio Hernández Montilla**, 2023.
