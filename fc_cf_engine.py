from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple


@dataclass
class Rule:
    rule_id: str
    description: str
    condition: Callable[[Dict], bool]
    conclusion_key: str
    recommendation: str
    cf_rule: float


def combine_cf(cf1: float, cf2: float) -> float:
    if cf1 >= 0 and cf2 >= 0:
        return cf1 + cf2 * (1.0 - cf1)
    if cf1 <= 0 and cf2 <= 0:
        return cf1 + cf2 * (1.0 + cf1)
    denom = 1.0 - min(abs(cf1), abs(cf2))
    return (cf1 + cf2) / denom if denom != 0 else 0.0


def default_rules(cf_overrides: Dict[str, float] | None = None) -> List[Rule]:
    overrides = cf_overrides or {}

    def get_cf(rid: str, base: float) -> float:
        return float(overrides.get(rid, base))

    return [
        Rule(
            "R1",
            "IF ml_potable == 0 THEN risiko_tidak_layak",
            lambda f: f.get("ml_potable") == 0,
            "status_risiko",
            "Air terindikasi belum memenuhi kelayakan konsumsi menurut model ML; lakukan pemeriksaan lanjutan sebelum diminum.",
            get_cf("R1", 0.75),
        ),
        Rule(
            "R2",
            "IF ph < 6.5 THEN asam_korosif",
            lambda f: f.get("ph", 7.0) < 6.5,
            "filtrasi_media_alkali",
            "Gunakan media penetral pH / kalsit atau filtrasi bertingkat agar pH berada di kisaran 6,5–8,5.",
            get_cf("R2", 0.80),
        ),
        Rule(
            "R3",
            "IF ph > 8.5 THEN basa_tinggi",
            lambda f: f.get("ph", 7.0) > 8.5,
            "filtrasi_karbon_aktif",
            "Gunakan filtrasi adsorpsi/karbon aktif dan uji ulang pH sebelum pemanfaatan domestik.",
            get_cf("R3", 0.70),
        ),
        Rule(
            "R4",
            "IF turbidity > 5.0 THEN kekeruhan_tinggi",
            lambda f: f.get("Turbidity", 0.0) > 5.0,
            "filtrasi_pasir_sedimen",
            "Lakukan pengendapan awal dan filtrasi pasir silika/sedimen untuk menurunkan kekeruhan (acuan <= 5 NTU).",
            get_cf("R4", 0.85),
        ),
        Rule(
            "R5",
            "IF hardness > 250.0 THEN kesadahan_tinggi",
            lambda f: f.get("Hardness", 0.0) > 250.0,
            "pelunakan_air_hard",
            "Gunakan resin penukar ion (water softener) untuk mengurangi kerak akibat kesadahan tinggi.",
            get_cf("R5", 0.72),
        ),
        Rule(
            "R6",
            "IF fe_mg_l > 0.3 THEN pencemaran_besi_kendari",
            lambda f: f.get("fe_mg_l", 0.0) > 0.3,
            "aerasi_filtrasi_besi",
            "Gunakan aerasi kontak udara diikuti filtrasi pasir mangan/ferrolite untuk mengurangi kadar besi (Fe > 0,3 mg/L).",
            get_cf("R6", 0.88),
        ),
        Rule(
            "R7",
            "IF coliform_mpn > 0 OR ecoli_mpn > 0 THEN risiko_mikrobiologi",
            lambda f: f.get("coliform_mpn", 0.0) > 0 or f.get("ecoli_mpn", 0.0) > 0,
            "perebusan_disinfeksi",
            "Masak air hingga mendidih sempurna / lakukan disinfeksi aman sebelum konsumsi dan periksa jarak dengan septik tank.",
            get_cf("R7", 0.92),
        ),
        Rule(
            "R8",
            "IF ml_potable == 1 AND ph_ok AND turb_ok AND fe_ok AND micro_ok THEN layak_dengan_kehati_hatian",
            lambda f: (
                f.get("ml_potable") == 1
                and 6.5 <= f.get("ph", 7.0) <= 8.5
                and f.get("Turbidity", 0.0) <= 5.0
                and f.get("fe_mg_l", 0.0) <= 0.3
                and f.get("coliform_mpn", 0.0) == 0
                and f.get("ecoli_mpn", 0.0) == 0
            ),
            "status_layak",
            "Parameter utama berada pada rentang aman; tetap jaga kebersihan wadah/sumur dan lakukan pemantauan berkala.",
            get_cf("R8", 0.78),
        ),
    ]


def run_forward_chaining(
    facts: Dict,
    cf_overrides: Dict[str, float] | None = None,
    cf_evidence: float = 1.0,
) -> Tuple[Dict[str, Dict], List[str]]:
    rules = default_rules(cf_overrides)
    fired_ids = set()
    trace: List[str] = []
    conclusions: Dict[str, Dict] = {}

    changed = True
    step = 0
    while changed:
        changed = False
        for rule in rules:
            if rule.rule_id in fired_ids:
                continue
            if rule.condition(facts):
                step += 1
                fired_ids.add(rule.rule_id)
                changed = True

                effective_cf = rule.cf_rule * cf_evidence
                key = rule.conclusion_key
                if key not in conclusions:
                    conclusions[key] = {
                        "cf": effective_cf,
                        "recommendation": rule.recommendation,
                        "rules": [rule.rule_id],
                    }
                else:
                    conclusions[key]["cf"] = combine_cf(conclusions[key]["cf"], effective_cf)
                    conclusions[key]["rules"].append(rule.rule_id)

                trace.append(
                    f"Langkah {step}: Aturan {rule.rule_id} aktif ({rule.description}) -> "
                    f"Topik '{key}', CF={effective_cf:.2f}, CF gabungan={conclusions[key]['cf']:.2f}"
                )

    return conclusions, trace