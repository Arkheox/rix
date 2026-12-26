# Archive : essais non retenus (novembre 2026)

Carnets d'entraînement gardés pour mémoire. Ils ne servent plus et ont été retirés de Kaggle, avec les datasets
qu'ils lisaient : ils ne peuvent donc pas être relancés tels quels. Les carnets utiles sont dans le dossier parent.
Notes complètes : [`docs/EXPERIMENTS.md`](../../../docs/EXPERIMENTS.md), § 3.

| Carnet | Essai | Résultat |
|---|---|---|
| `georas2vec-finetune` | court réentraînement de la v0.7 avec fond topographique | non retenu |
| `georas2vec-full` | réentraînement complet, fond topographique et failles fines | rejeté |
| `georas2vec-mix-test` | essai court avec de vraies cartes BRGM | rejeté |
| `georas2vec-joint` | entraînement complet sur les deux types de cartes (sur Kaggle : `georas2vec-v08`, à ne pas confondre avec la v0.8 publiée) | rejeté |
| `georas2vec-ft07` | réentraînement de la v0.7 avec 5 % de BRGM | rejeté |
| `georas2vec-seed` | recette v0.7 avec une autre graine | mesure du bruit entre deux entraînements |
| `georas2vec-film` | conditionnement FiLM avec bande de tolérance | rejeté (erreur de conception) |
| `georas2vec-film2` | conditionnement FiLM sans bande de tolérance | rejeté |
