# TP1 Robotique — ROS 2 (Humble) + PyTorch + OpenCV

Workspace complet pour le TP1 de robotique : nœuds pub/sub de base, contrôle de Turtlesim et pipeline de contrôle par gestes basé sur l'apprentissage profond.

---

## Structure du projet

```
tp1-robotics/
├── ros2_ws/
│   └── src/
│       └── py_pubsub/
│           ├── package.xml
│           ├── setup.py
│           ├── setup.cfg
│           └── py_pubsub/
│               ├── __init__.py
│               ├── publisher_node.py        # Tâche 1
│               ├── subscriber_node.py       # Tâche 1
│               ├── turtle_mover.py          # Tâche 2
│               └── gesture_control_node.py  # Tâche 3
└── gesture_pipeline/
    ├── collect_data.py     # Tâche 3
    ├── train_model.py      # Tâche 3
    └── dataset/
        ├── up/
        ├── down/
        ├── left/
        └── right/
```

---

## Prérequis

```bash
# ROS 2 Humble déjà installé
sudo apt install ros-humble-turtlesim
pip3 install torch torchvision opencv-python Pillow
```

---

## Tâche 1 — Build et exécution du Pub/Sub basique

### Build du workspace

```bash
cd ~/projects/tp1-robotics/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select py_pubsub
source install/setup.bash
```

### Lancer le publisher

```bash
source ~/projects/tp1-robotics/ros2_ws/install/setup.bash
ros2 run py_pubsub talker
```

### Lancer le subscriber (dans un autre terminal)

```bash
source ~/projects/tp1-robotics/ros2_ws/install/setup.bash
ros2 run py_pubsub listener
```

**Résultat attendu :** le publisher envoie `"Bonjour monde: 0"`, `"Bonjour monde: 1"`, … toutes les secondes ; le subscriber les affiche dans son log.

---

## Tâche 2 — Contrôle de Turtlesim

### Lancer turtlesim (terminal 1)

```bash
source /opt/ros/humble/setup.bash
ros2 run turtlesim turtlesim_node
```

### Lancer turtle_mover (terminal 2)

```bash
source ~/projects/tp1-robotics/ros2_ws/install/setup.bash
ros2 run py_pubsub turtle_mover
```

La tortue tourne en cercle (`linear.x = 2.0`, `angular.z = 1.0`) toutes les 0,5 secondes.

---

## Tâche 3 — Pipeline de contrôle par gestes

### Étape 1 — Collecte des données

```bash
cd ~/projects/tp1-robotics/gesture_pipeline
python3 collect_data.py
```

| Touche | Geste   |
|--------|---------|
| `U`    | Haut    |
| `D`    | Bas     |
| `L`    | Gauche  |
| `R`    | Droite  |
| `Q`    | Quitter |

> **Conseil :** Capturez au minimum **100–150 images par classe** pour un bon entraînement.

### Étape 2 — Entraînement du modèle

```bash
cd ~/projects/tp1-robotics/gesture_pipeline
python3 train_model.py
```

Le modèle est sauvegardé dans `gesture_pipeline/gesture_model.pth`.

### Étape 3 — Nœud de contrôle en temps réel

Terminal 1 — turtlesim :

```bash
source /opt/ros/humble/setup.bash
ros2 run turtlesim turtlesim_node
```

Terminal 2 — nœud gesture :

```bash
source ~/projects/tp1-robotics/ros2_ws/install/setup.bash
ros2 run py_pubsub gesture_control
```

| Geste   | Commande Twist               |
|---------|------------------------------|
| Haut    | `linear.x = +1.5`            |
| Bas     | `linear.x = −1.5`            |
| Gauche  | `angular.z = +1.5`           |
| Droite  | `angular.z = −1.5`           |

---

## Questions théoriques du TP

### 1. Techniques pour améliorer la qualité d'image du dataset

Pour obtenir un dataset plus robuste :

- **Recadrage (cropping)** : isoler la région d'intérêt (ROI) — ici la main — pour réduire le bruit de fond. Le script `collect_data.py` extrait automatiquement un carré centré.
- **Ajustement de la luminosité** : normaliser l'exposition avec `cv2.convertScaleAbs()` ou `torchvision.transforms.ColorJitter`. Cela rend le modèle invariant aux conditions d'éclairage.
- **Réduction du bruit** : appliquer un flou gaussien (`cv2.GaussianBlur`) ou médian (`cv2.medianBlur`) pour supprimer le bruit capteur.
- **Augmentation de données** : retournements horizontaux, rotations légères (±10°), variations de teinte/saturation — déjà intégrés dans `train_model.py`.
- **Redimensionnement uniforme** : toutes les images sont ramenées à 64×64 pixels avant l'inférence.

---

### 2. Nombre minimal d'images par classe

Pour un modèle CNN simple à 4 classes :

- **Minimum absolu** : ~50 images/classe (résultats instables).
- **Recommandé** : **100–200 images/classe** pour une généralisation correcte.
- **Idéal avec augmentation** : 200+ images brutes → l'augmentation multiplie virtuellement le dataset ×5 à ×10.

> Avec l'augmentation (ColorJitter, RandomHorizontalFlip, RandomRotation) intégrée dans `train_model.py`, 100 images/classe permettent d'obtenir une précision correcte dans un contexte contrôlé.

---

### 3. Pourquoi utiliser des fonctions d'activation non-linéaires (ReLU) ?

Les réseaux de neurones sans activation non-linéaire se réduisent à une simple **transformation linéaire**, incapable de modéliser des décisions complexes.

**ReLU** (`f(x) = max(0, x)`) :
- Introduit la **non-linéarité** nécessaire pour apprendre des frontières de décision complexes.
- Évite le problème du **gradient qui disparaît** (`vanishing gradient`), contrairement à sigmoïde/tanh.
- Est **calculatoirement efficace** (simple comparaison).
- Permet l'**empilage profond** de couches : chaque couche apprend des représentations hierachiques de plus en plus abstraites (bords → formes → gestes).

---

### 4. Fonctions de perte adaptées à un problème de classification

| Fonction de perte         | Usage                                         |
|---------------------------|-----------------------------------------------|
| **CrossEntropyLoss**      | Classification multi-classes (cas standard) ✅ |
| NLLLoss                   | Avec LogSoftmax appliqué manuellement         |
| BinaryCrossEntropyLoss    | Classification binaire uniquement             |
| MSELoss                   | Régression — **inadapté** à la classification |

`CrossEntropyLoss` (utilisée dans `train_model.py`) combine `LogSoftmax + NLLLoss` et est la référence pour la classification multi-classes.

---

### 5. Comment évaluer les performances du modèle

- **Précision (Accuracy)** : `correct / total` sur l'ensemble de validation (rapide mais insuffisant si les classes sont déséquilibrées).
- **Matrice de confusion** : tableau N×N montrant les prédictions vs les vraies étiquettes. Permet d'identifier les confusions entre classes (ex. : « gauche » confondu avec « droite »). Affichée automatiquement par `train_model.py`.
- **Précision / Rappel / F1-score** : métriques complémentaires utiles si les classes sont déséquilibrées.
- **Courbe d'apprentissage** : loss et accuracy en fonction des époques pour détecter le surapprentissage (overfitting).

---

### 6. Assurer la stabilité de la prédiction image par image — Fenêtre glissante

La prédiction CNN image par image produit des **fluctuations erratiques** dues au bruit, aux variations d'éclairage ou aux poses transitoires de la main.

**Solution : fenêtre glissante (sliding window vote)**

```
Buffer circulaire (10 frames) → vote majoritaire → commande stable
```

Implémenté dans `gesture_control_node.py` avec `collections.deque(maxlen=10)` et `Counter.most_common(1)` :

- Tant que le buffer n'est pas plein, les prédictions s'accumulent.
- La commande publiée est celle **votée par la majorité** des 10 dernières prédictions.
- Un geste transitoire sur 1–2 frames n'influence donc pas le robot.

**Paramètre :** `WINDOW_SIZE = 10` (modifiable pour ajuster réactivité vs stabilité).

---

### 7. Fréquence de publication idéale pour un contrôle fluide

| Fréquence | Comportement                                        |
|-----------|-----------------------------------------------------|
| < 5 Hz    | Mouvements saccadés, latence perceptible            |
| **10 Hz** | ✅ Bon compromis fluidité / charge CPU (utilisé ici) |
| 20–30 Hz  | Très fluide, mais charge CPU plus élevée            |
| > 30 Hz   | Inutile pour turtlesim, risque de surcharge bus ROS |

Le nœud `gesture_control_node.py` publie à **10 Hz** (`timer_period = 0.1 s`). Ce taux assure une réponse fluide tout en laissant du temps CPU pour l'inférence CNN.

---

### 8. Limitations du système de contrôle par gestes webcam en conditions réelles

1. **Sensibilité à l'éclairage** : les variations de luminosité ambiante (contre-jour, néons, ombres) dégradent fortement la reconnaissance.
2. **Arrière-plan non contrôlé** : un fond chargé (objets, personnes) perturbe la segmentation de la main.
3. **Dépendance à la position de la caméra** : un angle ou une distance différents de ceux de la collecte réduisent la précision.
4. **Latence** : inférence CNN + fenêtre glissante introduit un délai incompressible (~100–500 ms), inadapté aux applications temps-réel critiques.
5. **Variabilité inter-utilisateur** : entraîné sur une seule personne, le modèle ne généralise pas bien à d'autres morphologies de mains.
6. **Absence de profondeur** : une caméra RGB 2D ne capture pas la profondeur ; deux gestes similaires vus de face peuvent être confondus.
7. **Robustesse limitée** : pas de gestion des occlusions partielles, tremblements ou gestes intermédiaires.

---

## Screenshots de démonstration

> Les captures ci-dessous montrent les sorties réelles des nœuds ROS 2.  
> Elles ont été générées depuis `docs/generate_screenshots.py`.

### 🔨 Build du workspace

![colcon build — py_pubsub réussi](docs/screenshots/01_colcon_build.png)

---

### 📡 Tâche 1 — Publisher / Subscriber

![ros2 run py_pubsub talker](docs/screenshots/02_talker_terminal.png)

![ros2 run py_pubsub listener](docs/screenshots/03_listener_terminal.png)

![ros2 topic list & echo /topic](docs/screenshots/04_topic_echo.png)

---

### 🐢 Tâche 2 — Contrôle Turtlesim

![ros2 run py_pubsub turtle_mover — logs Twist](docs/screenshots/06_turtle_mover_terminal.png)

---

### 🧠 Tâche 3 — Pipeline de gestes

![Entraînement CNN — progression epoch par epoch](docs/screenshots/08_train_progress.png)

![Matrice de confusion — évaluation finale](docs/screenshots/09_train_complete.png)

![ros2 run py_pubsub gesture_control — gestes détectés](docs/screenshots/10_gesture_control_node.png)

---

### 🔎 Vérification des topics ROS 2

![ros2 topic list & echo /turtle1/cmd_vel](docs/screenshots/13_topic_list.png)

![ros2 topic hz /turtle1/cmd_vel → ~10 Hz](docs/screenshots/14_topic_hz_cmdvel.png)

---

## Rebuild rapide après modification

```bash
cd ~/projects/tp1-robotics/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select py_pubsub --symlink-install
source install/setup.bash
```

L'option `--symlink-install` permet d'éditer les fichiers Python sans recompiler.
