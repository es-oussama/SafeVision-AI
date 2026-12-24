"""Human-readable current observations and temporal evidence in both media views."""

from src.i18n import choose, tr


def temporal_rows(tracks, language):
    phases = {
        'pending_confirmation': ('Confirmation en attente', 'Pending confirmation'),
        'confirmed_current': ('EPI actuels confirmés', 'Current PPE confirmed'),
        'pending_review': ('À vérifier · en attente', 'Pending review'),
        'confirmed_review': ('À vérifier · persistant', 'Persistent review'),
        'pending_recovery': ('Retour des EPI · en attente', 'Pending recovery'),
        'uncertain': ('Observation incertaine', 'Uncertain observation'),
    }
    flags = {
        'ambiguous': ('Association ambiguë', 'Ambiguous association'),
        'low_confidence': ('Faible confiance', 'Low confidence'),
        'status_unavailable': ('Statut indisponible', 'Status unavailable'),
        'partial': ('Personne partielle', 'Partial person'),
        'small': ('Petite personne', 'Small person'),
    }
    rows = []
    for observation in tracks:
        evidence = observation.get('temporal') or {}
        phase = evidence.get('phase')
        rows.append({
            'ID': observation.get('display_id', '–'),
            choose(language, 'Statut actuel', 'Current status'): tr(observation['status'], language) if observation.get('status') else '–',
            choose(language, 'Suivi temporel', 'Temporal evidence'): choose(language, *phases[phase]) if phase in phases else '–',
            choose(language, 'Observations consécutives', 'Consecutive observations'): evidence.get('consecutive_observations', 0),
            choose(language, 'Incertitudes / contexte', 'Uncertainty / context'): ', '.join(
                choose(language, *flags[flag]) if flag in flags else flag
                for flag in (*evidence.get('uncertainty_flags', ()), *evidence.get('context_flags', ()))),
        })
    return rows
