"""
DineSight AI - Phase 1 Intelligence Package
===========================================
Hierarchical scene understanding, restaurant occupancy classification,
and customer/waiter/manager role classification modules.
"""

__all__ = [
    "FrameOccupancyPrediction",
    "FrameRoleObservation",
    "FrameScenePrediction",
    "OccupancyClassifier",
    "OccupancyLabel",
    "PersonRole",
    "PersonRoleHint",
    "ROLE_CLASS_ORDER",
    "RoleClassifier",
    "SceneClassifier",
    "SceneLabel",
    "TrackRoleAggregator",
    "TrackRoleSummary",
    "VideoOccupancyClassification",
    "VideoRoleEvaluation",
    "VideoSceneClassification",
]


def __getattr__(name: str):
    scene_exports = {
        "FrameScenePrediction",
        "SceneClassifier",
        "SceneLabel",
        "VideoSceneClassification",
    }
    occ_exports = {
        "FrameOccupancyPrediction",
        "OccupancyClassifier",
        "OccupancyLabel",
        "PersonRoleHint",
        "VideoOccupancyClassification",
    }
    role_exports = {
        "FrameRoleObservation",
        "PersonRole",
        "ROLE_CLASS_ORDER",
        "RoleClassifier",
        "TrackRoleAggregator",
        "TrackRoleSummary",
        "VideoRoleEvaluation",
    }
    if name in scene_exports:
        from backend.app.core.intelligence import scene_classifier
        return getattr(scene_classifier, name)
    if name in occ_exports:
        from backend.app.core.intelligence import occupancy_classifier
        return getattr(occupancy_classifier, name)
    if name in role_exports:
        from backend.app.core.intelligence import role_classifier
        return getattr(role_classifier, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
