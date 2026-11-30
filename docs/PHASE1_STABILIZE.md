# Phase 1 — Stabilisation

## Objectif

Rendre le package ARSLM installable et exécutable en from-scratch.

## Fait dans cette phase

- [x] `arslm/core/__init__.py` — exports clairs des blocs attention / recurrent
- [x] `pyproject.toml` allégé (torch + numpy uniquement en core)
- [x] Version alignée `0.2.0`
- [x] Description repositionnée (Adaptive **Recurrent State** Language Model)
- [x] Script `scripts/smoke_test.py` (import + forward + generate + loss)
- [x] Signatures `model.py` ↔ `attention.py` / `recurrent.py` vérifiées (compatibles)

## Action manuelle obligatoire : retirer `.venv` du tracking Git

Le dossier `.venv` est encore versionné (trop volumineux pour être supprimé fichier par fichier via l’API). Sur ta machine :

```bash
cd ARSLM
git checkout main   # ou phase1/stabilize
git pull

# Retirer du index Git sans supprimer localement
git rm -r --cached .venv

# Vérifier que .gitignore contient bien .venv/
git status

git commit -m "chore: stop tracking .venv"
git push
```

## Vérification locale

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/smoke_test.py
```

Attendu : `Phase 1 smoke test: ALL PASSED`

## Critères de fin de Phase 1

| Critère | Statut |
|---------|--------|
| `from arslm import ARSLM, ARSLMConfig` | OK si smoke test passe |
| Forward + generate | Couvert par smoke test |
| `pip install -e .` | pyproject allégé |
| `.venv` hors Git | **À faire en local** |
| Point d’entrée package unique | `arslm/` |
