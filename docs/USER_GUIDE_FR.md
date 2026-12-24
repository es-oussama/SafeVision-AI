# Guide d’utilisation de SafeVision AI V4

## Démarrer

Dans PowerShell, ouvrir le projet sur D: puis lancer le script.

```powershell
Set-Location -LiteralPath 'D:\SafeVision-AI'
.\run.ps1
```

Ouvrir [l’application locale](http://localhost:8501). La barre latérale choisit la langue, le thème, le modèle et les réglages. Balanced conserve le choix historique au démarrage. Sélectionner **Expérimental · V4** pour la démonstration du modèle V4.

## Choisir le mode

| Usage | Configuration conseillée | Point de contrôle |
|---|---|---|
| Image | V4, 640 px, confiance 0,25, IoU 0,45 | Casques sombres, petits objets et limites des boîtes |
| Vidéo hors ligne | V4, une frame sur 1, mêmes seuils | Travailleurs omis et EPI non associés |
| Webcam CPU | Fast, 416 px, mêmes seuils, ByteTrack actif | Latence et fragmentation des trajectoires |
| Comparaison axée Precision | Detailed · V3 | Plus forte Precision globale du lot provisoire à confiance 0,25 |

La recommandation V4 s’appuie sur les meilleures mAP du lot indépendant provisoire. Les erreurs varient selon la scène. Le test réservé conserve les seuils déjà fixés.

## Analyser une image

Dans **Analyse d’image**, importer un JPEG ou PNG, puis cliquer **Analyser l’image**. Utiliser côte à côte, comparateur, annotations, scores et zoom pour examiner le résultat. La limite applicative est de 20 Mio et 24 mégapixels.

Les boîtes des personnes et des EPI utilisent les coordonnées de l’image originale. Les compteurs distinguent personnes, casques, gilets, statuts détectés et EPI non associés. Préparer les exports puis télécharger PNG, CSV, JSON ou PDF vers D:. Les rapports gardent le modèle producteur, même après un changement de sélection.

## Analyser une vidéo

Dans **Analyse vidéo**, importer un MP4 et conserver une frame sur 1 pour l’analyse complète. Lancer le traitement et attendre la fin. Télécharger la vidéo annotée, le CSV et le JSON. Les frames exportées gardent les timestamps et la cadence source.

Activer ByteTrack pour observer les trajectoires. Les détections cumulées comptent les occurrences sur les frames. Les trajectoires distinctes comptent les fragments suivis dans une session. Une sortie ou une longue occultation peut créer un nouvel ID.

## Utiliser la webcam

Sélectionner Fast, ouvrir **Surveillance en direct**, autoriser la caméra et démarrer. Arrêter le flux avant de changer de matériel ou de lancer une autre application caméra. Consulter les diagnostics pour distinguer débit d’analyse, émission serveur et présentation navigateur.

Effectuer le [test physique rapide](WEBCAM_QUICK_TEST_FR.md). Il fournit les gestes personnels et la fiche de résultats à conserver.

## Interpréter les statuts

**Conforme détecté** correspond à une personne avec casque et gilet détectés et associés. **À vérifier** demande une inspection de l’image, des équipements visibles et de leur association. Un EPI occulté, une personne mal localisée ou une omission du détecteur peut provoquer cet état.

Le suivi confirme les événements dans le temps et évite leur répétition sur chaque frame. Les statuts courants restent liés aux observations courantes. Toute décision de sécurité relève des contrôles humains du site.

## Consulter les preuves

La page **Performances** présente les 28 photos avec leur référence IA provisoire, les 30 frames de diagnostic, les trois vidéos, les courbes Colab et les mesures CPU. **À propos** décrit la méthode et les sources. Le [rapport technique](TECHNICAL_REPORT.md) précise les limites et la portée des métriques.

Les illustrations de l’accueil sont identifiées dans l’interface. Pour une démonstration sur des pixels réels, choisir une image de [medias_test](../medias_test/README.md) ou du diagnostic.
