Tu vas créer un notebook Jupyter pédagogique complet `understanding_propmolflow.ipynb` 
pour permettre à un ML engineer de comprendre et contribuer au projet PropMolFlow 
de zéro.

## Objectif
À l'issue du notebook, le lecteur doit pouvoir :
- Comprendre les fondements théoriques du flow matching (continu et discret)
- Comprendre l'équivariance SE(3) et pourquoi elle est critique en chimie 3D
- Lire et naviguer dans le code source du projet sans être perdu
- Lancer un entraînement, un sampling, une évaluation
- Identifier où intervenir pour modifier/améliorer le modèle

## Structure demandée (cellules markdown + code exécutable)

### Partie 1 — Contexte & Motivation (théorique)
- Pourquoi générer des molécules 3D ? Lien propriétés ↔ structure
- Le dataset QM9 : visualiser quelques molécules, les 6 propriétés (alpha, cv, gap, homo, lumo, mu), distributions
- Problème posé : génération conditionnée sur propriété → formulation probabiliste

### Partie 2 — Flow Matching : les fondements
- Intuition : transport de distributions (prior → data)
- Continuous Normalizing Flows vs Flow Matching (pourquoi FM est plus efficace)
- Implémentation minimale d'un flow matching 1D en numpy/torch avec visualisation
- Interpolant scheduler : linéaire vs cosine — montrer l'effet visuellement
- CTMC (Continuous-Time Markov Chain) pour les features discrètes : intuition + exemple jouet

### Partie 3 — Équivariance SE(3) & GVP
- Pourquoi l'équivariance est non-négociable pour la chimie 3D
- Scalaires vs vecteurs dans GVP — schéma explicatif
- Demo : vérifier l'équivariance empiriquement sur un batch QM9 avec le vrai `gvp.py` du projet
- Lire `vector_field.py` : guided tour commenté des composants clés

### Partie 4 — Architecture complète de PropMolFlow
- Schéma du pipeline global : prior → interpolation → GVP vector field → molécule
- Lire `flowmol.py` : training step, validation step, sampling step — annoté
- Property embeddings : embedding scalaire vs expansion gaussienne — comparer les deux
- Comment le conditionnement sur propriété est injecté dans le réseau

### Partie 5 — Pipeline de données
- Lire un fichier de données QM9 préprocessé, inspecter les tenseurs
- `dataset.py` et `data_module.py` : ce que contient un batch, shapes des tenseurs
- `priors.py` : visualiser les distributions prior pour coordonnées et features discrètes
- `samplers.py` : pourquoi grouper par nombre d'atomes

### Partie 6 — Entraînement
- Lire un fichier de config YAML, expliquer chaque section
- Lancer un micro-entraînement (2-3 steps) sur CPU pour vérifier que tout tourne
- Monitoring : quelles métriques suivre dans W&B, comment interpréter les courbes de loss

### Partie 7 — Sampling & Évaluation
- Lancer un sampling sur le checkpoint fourni (petit batch, 10 molécules)
- Visualiser les molécules générées avec py3Dmol
- `metrics.py` : validity, stability — comment sont calculés, les inspecter sur les samples
- Évaluer l'erreur MAE sur la propriété conditionnée avec le régresseur

### Partie 8 — Comment contribuer
- Carte mentale des fichiers clés et leur rôle
- Checklist : comment ajouter une nouvelle propriété, un nouveau dataset, modifier l'architecture
- Tests rapides pour vérifier qu'une modification ne casse rien
- Pièges courants et debugging tips

## Contraintes techniques
- Chaque cellule de code doit être exécutable dans l'environnement `propmolflow`
- Utiliser des `# EXPLICATION :` inline dans le code pour annoter les lignes importantes
- Chaque section commence par une cellule markdown avec : contexte, objectif, ce qu'on va faire
- Inclure des assertions/checks pour valider les shapes et les valeurs à chaque étape
- Les visualisations matplotlib/py3Dmol doivent être inline
- Si une cellule nécessite un GPU ou un checkpoint, l'indiquer clairement avec une cellule markdown dédiée
- Utiliser les vrais fichiers du projet (imports directs depuis `propmolflow/`)

## Format de livraison
Un seul fichier `understanding_propmolflow.ipynb` à la racine du projet.
Environ 80-120 cellules. Qualité publication.