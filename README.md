
# ePhoto ANTS - Application V1

## Fonctionnalités

- Ouvre un explorateur pour choisir une photo
- Affiche la photo
- Réglage zoom : agrandir / rétrécir
- Réglage vertical : haut / bas
- Zone de signature à la souris
- Envoi vers l'API ephoto.io :
  - POST /v1/ephotos
  - upload photo via URL PUT signée
  - upload signature via URL PUT signée

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

Crée un fichier `.env` à côté de `app_ephoto.py` :

```env
EPHOTO_API_KEY=eph_test_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Ne partage jamais cette clé.

## Lancement

```bash
python app_ephoto.py
```

## Remarque

Cette V1 envoie les fichiers et récupère l'identifiant de demande.
La récupération automatique du code ePhoto final pourra être ajoutée ensuite via :
- polling d'un endpoint de statut si disponible
- webhook si configuré côté ephoto.io
