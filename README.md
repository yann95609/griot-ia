<p align="center">
  <img src="assets/logo.png" alt="Logo Griot IA" width="120" />
</p>

# Griot IA

**Promesse :** *« Donne tes documents et une durée, reçois une IA spécialiste, avec la preuve qu'elle s'est améliorée. »*

Griot IA automatise l'entraînement spécialisé (fine-tuning LoRA/QLoRA via **Unsloth**) d'un modèle d'IA sur un domaine précis à partir de documents fournis par l'utilisateur, sans nécessiter de savoir coder ni de posséder de GPU local.

## Fonctionnalités incluses

- **Interface web locale & mobile (thème Kora) :** en français, servie par FastAPI (`http://127.0.0.1:7860`), avec mode clair/sombre permanent et barre de navigation mobile.
- **Préparation locale des documents (F2, F3, F4) :** import PDF textuels (`pypdf`), Word (`.docx`), texte (`.txt`, `.md`) et `.jsonl` ; suppression des doublons et lignes vides ; blocage par défaut des données personnelles sensibles ; relecture/édition des Q/R et séparation étanche entraînement / jeu de test (10–20 %).
- **Entraînement sur GPU Kaggle (F5, F6, F9) :** lancement depuis le PC via l'API Kaggle (`notebooks/poc_unsloth_train.ipynb` et `notebooks/griot_train.ipynb`), dataset privé Kaggle, estimation des étapes selon la durée et arrêt propre à la durée limite.
- **Canal de suivi privé Hugging Face (F7, F8) :** suivi de l'étape, de la perte, du temps écoulé/restant et points de contrôle pour reprendre après coupure.
- **Évaluation avant / après (F10) :** scores honnêtes sur le jeu de test incluant progrès, absence de gain ou dégradation et exemples d'échecs, avec export Markdown.
- **Mode mémoire `memory.md` (F12, F13) :** journal local des corrections validées pour les modèles fermés par API, avec rechargement ciblé et résumé automatique.
- **Centre de paramètres complet :** comptes & clés API (`.env` uniquement), paramètres LoRA/modèle, mode avancé développeur (F11), confidentialité et apparence.

## Installation rapide (Windows)

### Méthode simple (non technique)
1. Double-cliquez sur `lancer_griot_ia.bat`.
2. L'environnement Python s'installe automatiquement au premier lancement et l'application s'ouvre dans votre navigateur sur `http://127.0.0.1:7860`.

### Méthode développeur (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Renseignez ensuite vos identifiants dans `.env` (ou directement depuis l'écran **1. Connexion** / **Paramètres** de l'application) :
- `KAGGLE_USERNAME` et `KAGGLE_API_TOKEN` (ou `KAGGLE_KEY`) — avec compte Kaggle vérifié par téléphone pour le GPU.
- Optionnel : `HF_TOKEN` et `GRIOT_HF_REPO` pour le canal de suivi privé Hugging Face.

> **Sécurité :** ne jamais écrire de clé API ou jeton dans le code, les notebooks, `memory.md` ou les journaux.

## Lancement

```powershell
# Interface web (PC et mobile)
.\.venv\Scripts\python.exe scripts/launch_ui.py

# Vérifier la configuration Kaggle et lancer le POC en ligne de commande
.\.venv\Scripts\python.exe scripts/run_poc.py --check
.\.venv\Scripts\python.exe scripts/run_poc.py --push --wait

# Préparer des documents en ligne de commande
.\.venv\Scripts\python.exe scripts/prepare_data.py assets/demo_cyber/01_hameconnage_sms.txt --domain "Cybersécurité" --auto-approve
```

## Tests automatisés

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Déploiement en ligne sécurisé (Render / Hugging Face Spaces)

Le dépôt inclut `Dockerfile` et `render.yaml` pour héberger l'application tout en protégeant votre compte Kaggle :
- Définissez `GRIOT_ACCESS_CODE` dans les variables secrètes de l'hébergeur pour verrouiller l'accès par mot de passe (avec cookie de session signé `HttpOnly` et limitation anti-force brute).
- Renseignez `KAGGLE_USERNAME`, `KAGGLE_API_TOKEN` (et optionnellement `HF_TOKEN`, `GRIOT_HF_REPO`) uniquement dans les **Secrets** de l'hébergeur, jamais sur GitHub.
- `GRIOT_DATA_DIR=/tmp/griot_data` isole les fichiers de travail en environnement cloud.

## Licence

Ce projet est distribué sous licence **Apache 2.0** — voir le fichier [`LICENSE`](LICENSE) (Copyright 2026 yann95609).

> **Note sur les modèles et bibliothèques tierces :** les notebooks d'entraînement s'appuient sur le cœur d'Unsloth (Apache 2.0). Les modèles de base (ex. Qwen, Gemma, Llama) restent soumis à leurs licences respectives.


