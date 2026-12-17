# Diagnostic facturation GitHub Actions

Date: 2026-12-17. Compte: `benjaminpolydeq`. Dépôt: `ARSLM`.

## Constat

Le run [50126933032](https://github.com/benjaminpolydeq/ARSLM/actions/runs/50126933032) (PR #14) n'a exécuté aucune étape.

Message GitHub :

> The job was not started because your account is locked due to a billing issue.

Ce n'est pas un échec de pytest, de secret PyPI, ni de variable d'environnement. Le runner refuse le job avant le checkout.

## Ce que ce dépôt ne peut pas voir

L'API du dépôt ne renvoie ni solde, ni carte, ni verrou de facturation. Le diagnostic se fait dans les réglages du compte.

## Contrôles, dans l'ordre

1. [Billing and licensing](https://github.com/settings/billing) : paiement refusé, solde, ou essai Copilot encore en attente.
2. [Payment information](https://github.com/settings/billing/payment_information) : nom et adresse complets, puis enregistrer. Une autorisation de carte refusée verrouille aussi le palier gratuit.
3. [Spending limits](https://github.com/settings/billing/spending_limit) : limite Actions à 0 $ si le dépôt public doit rester gratuit. Un dépôt public sur GitHub Free n'a pas besoin de budget payant.
4. Si la page est vide ou le bouton ne sauve pas : ticket [Billing support](https://support.github.com/contact), catégorie Billing, avec le lien du run et la phrase exacte ci-dessus.

GitHub indique que le compte se débloque quand un paiement est accepté, parfois après quelques heures. Ensuite, relancer les jobs de la PR #14.

## Hors sujet

Secrets `PYPI_API_TOKEN` / `TEST_PYPI_API_TOKEN` et environnements `pypi` / `testpypi` ne concernent que `publish.yml`.
