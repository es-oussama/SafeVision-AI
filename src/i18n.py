"""French / English vocabulary shared by reports, overlays and interface."""

import json
from functools import lru_cache
from pathlib import Path

TEXT = {
    "nav_dashboard": ("Accueil", "Overview"),
    "nav_image": ("Analyse d’image", "Image Analysis"),
    "nav_video": ("Analyse vidéo", "Video Analysis"),
    "nav_live": ("Surveillance en direct", "Live Monitoring"),
    "nav_performance": ("Performances du modèle", "Model Performance"),
    "nav_about": ("À propos du projet", "About Project"),
    "detected_compliant": ("Conforme détecté", "Detected compliant"),
    "check_hardhat": ("À vérifier : casque non détecté", "Review: hardhat not detected"),
    "check_vest": ("À vérifier : gilet non détecté", "Review: vest not detected"),
    "check_equipment": ("À vérifier : équipements non détectés", "Review: equipment not detected"),
    "review": ("À vérifier", "To review"),
    "people": ("Personnes détectées", "People detected"),
    "hardhats": ("Casques détectés", "Hardhats detected"),
    "vests": ("Gilets détectés", "Vests detected"),
    "compliant": ("Conformes détectés", "Detected compliant"),
    "unassigned": ("Équipements non associés", "Unassigned equipment"),
    "rate": ("Taux de conformité détectée", "Detected compliance rate"),
    "inference": ("Inférence modèle", "Model inference"),
    "total": ("Traitement total", "Total processing"),
    "none": ("Aucune personne détectée", "No person detected"),
    "yes": ("Oui", "Yes"), "no": ("Non détecté", "Not detected"),
    "person_id": ("Identifiant", "Person ID"),
    "person_conf": ("Confiance personne", "Person confidence"),
    "helmet": ("Casque", "Hardhat"), "vest": ("Gilet", "Safety vest"),
    "helmet_conf": ("Confiance casque", "Hardhat confidence"),
    "vest_conf": ("Confiance gilet", "Vest confidence"),
    "status": ("Statut", "Status"),
    "ambiguous": ("Association ambiguë", "Ambiguous association"),
    "partial": ("Visibilité partielle", "Partial visibility"),
    "small": ("Petite détection", "Small detection"),
    "warning": (
        "Outil d’assistance à la vérification humaine, non certifié pour la sécurité. "
        "Un équipement non détecté peut être présent. Les associations sont géométriques et peuvent être erronées.",
        "Human verification aid, not a certified safety system. Undetected equipment may be present. "
        "Geometric associations may be incorrect.",
    ),
    "original": ("Image originale", "Original image"),
    "annotated": ("Image annotée", "Annotated image"),
    "analyse": ("Analyser l’image", "Analyze image"),
    "exports": ("Exporter cette analyse", "Export this analysis"),
    "details": ("Vérification par personne", "Review by person"),
    "settings": ("Paramètres d’inférence", "Inference settings"),
    "confidence": ("Seuil de confiance", "Confidence threshold"),
    "iou": ("Seuil IoU · NMS", "IoU threshold · NMS"),
    "reset": ("Effacer les résultats de la session", "Clear session results"),
    "not_analyzed": ("Frame non analysée", "Frame not analyzed"),
}


@lru_cache(maxsize=2)
def vocabulary(language):
    path = Path(__file__).parent / "locales" / ("fr.json" if language == "fr" else "en.json")
    return json.loads(path.read_text(encoding="utf-8"))


def tr(key: str, language: str = "fr") -> str:
    if key in TEXT:
        return TEXT[key][0 if language == "fr" else 1]
    return vocabulary(language)[key]


def number(value, language="fr", digits=1):
    formatted = f"{value:,.{digits}f}"
    return formatted.replace(",", " ").replace(".", ",") if language == "fr" else formatted


def choose(language: str, french: str, english: str) -> str:
    return french if language == "fr" else english
