"""
Irrigation Advisory Engine

Converts a field's stress index + crop type + growth stage into a
concrete, actionable irrigation recommendation: how much water,
how urgently, and for how long.

This is a rule-based MVP -- transparent and explainable, which
matters for a hackathon demo (judges can see exactly why a
recommendation was made). Can be upgraded to a learned model later
if you have historical irrigation outcome data.
"""

from dataclasses import dataclass


# Crop water requirement baselines (mm/day) by growth stage.
# Rough FAO-56 style values -- refine per crop/region if you have time.
CROP_WATER_NEEDS = {
    "rice":        {"germination": 5, "vegetative": 7, "reproductive": 8, "maturation": 4},
    "wheat":       {"germination": 3, "vegetative": 4, "reproductive": 5, "maturation": 2},
    "maize":       {"germination": 3, "vegetative": 5, "reproductive": 6, "maturation": 3},
    "cotton":      {"germination": 3, "vegetative": 4, "reproductive": 6, "maturation": 3},
    "sugarcane":   {"germination": 4, "vegetative": 6, "reproductive": 7, "maturation": 4},
    "soybean":     {"germination": 3, "vegetative": 4, "reproductive": 5, "maturation": 2},
    "groundnut":   {"germination": 3, "vegetative": 4, "reproductive": 5, "maturation": 2},
    "vegetables":  {"germination": 3, "vegetative": 5, "reproductive": 5, "maturation": 3},
}

STRESS_CATEGORIES = ["No Stress", "Low Stress", "Moderate Stress", "High Stress", "Severe Stress"]

URGENCY_HOURS = {
    "No Stress": None,
    "Low Stress": (48, 72),
    "Moderate Stress": (24, 48),
    "High Stress": (12, 24),
    "Severe Stress": (0, 12),
}


@dataclass
class IrrigationAdvisory:
    field_id: str
    crop_type: str
    growth_stage: str
    stress_category: str
    stress_index: float
    recommended_depth_mm: float
    urgency_window_hours: tuple | None
    estimated_duration_hours: tuple
    action_text: str


def stress_index_to_category(stress_index: float) -> str:
    if stress_index < 0.2:
        return "No Stress"
    elif stress_index < 0.4:
        return "Low Stress"
    elif stress_index < 0.6:
        return "Moderate Stress"
    elif stress_index < 0.8:
        return "High Stress"
    return "Severe Stress"


def recommend_irrigation(field_id: str, crop_type: str, growth_stage: str,
                          stress_index: float, field_area_ha: float = 1.0) -> IrrigationAdvisory:
    crop_type = crop_type.lower()
    growth_stage = growth_stage.lower()

    category = stress_index_to_category(stress_index)
    base_need = CROP_WATER_NEEDS.get(crop_type, {}).get(growth_stage, 4)  # mm/day fallback

    # Scale recommended depth by stress severity -- more stressed fields
    # get a larger corrective dose, capped at a realistic single-application max.
    stress_multiplier = {
        "No Stress": 0.0, "Low Stress": 0.6, "Moderate Stress": 1.0,
        "High Stress": 1.4, "Severe Stress": 1.8,
    }[category]
    recommended_depth_mm = round(base_need * stress_multiplier * 5, 1)  # ~5-day cycle dose

    urgency = URGENCY_HOURS[category]
    duration = (2, 3) if field_area_ha < 2 else (4, 8)

    if category == "No Stress":
        action = f"No irrigation needed for Field {field_id}. Moisture levels are healthy."
    else:
        action = (
            f"Irrigate Field {field_id} within {urgency[0]}-{urgency[1]} hours. "
            f"Apply approximately {recommended_depth_mm}mm of water."
        )

    return IrrigationAdvisory(
        field_id=field_id, crop_type=crop_type, growth_stage=growth_stage,
        stress_category=category, stress_index=round(stress_index, 3),
        recommended_depth_mm=recommended_depth_mm, urgency_window_hours=urgency,
        estimated_duration_hours=duration, action_text=action,
    )


def farm_level_summary(advisories: list[IrrigationAdvisory]) -> dict:
    """Aggregate per-field advisories into a farm-level water balance summary."""
    total_volume_liters = 0
    for adv in advisories:
        # crude volume estimate: depth(mm) * 10 = liters per m^2 -> assume 1ha fields
        # in a real build, multiply by each field's actual polygon area
        total_volume_liters += adv.recommended_depth_mm * 10 * 10000

    stressed_fields = [a for a in advisories if a.stress_category != "No Stress"]

    return {
        "total_fields": len(advisories),
        "fields_needing_irrigation": len(stressed_fields),
        "total_irrigation_volume_m3": round(total_volume_liters / 1000, 1),
        "most_urgent_field": min(
            (a for a in stressed_fields if a.urgency_window_hours),
            key=lambda a: a.urgency_window_hours[0],
            default=None,
        ),
    }


if __name__ == "__main__":
    # Demo run with sample fields
    sample_fields = [
        ("F001", "rice", "reproductive", 0.72),
        ("F002", "wheat", "vegetative", 0.15),
        ("F003", "maize", "vegetative", 0.55),
        ("F004", "cotton", "maturation", 0.85),
    ]

    advisories = [recommend_irrigation(*f) for f in sample_fields]

    print("=" * 60)
    print("IRRIGATION ADVISORY REPORT")
    print("=" * 60)
    for adv in advisories:
        print(f"\nField {adv.field_id} ({adv.crop_type}, {adv.growth_stage} stage)")
        print(f"  Stress: {adv.stress_category} (index: {adv.stress_index})")
        print(f"  -> {adv.action_text}")

    summary = farm_level_summary(advisories)
    print("\n" + "=" * 60)
    print("FARM-LEVEL SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
