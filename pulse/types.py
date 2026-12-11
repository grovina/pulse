from dataclasses import dataclass
from enum import Enum


class System(str, Enum):
    METABOLIC = "metabolic"
    APPETITE = "appetite"
    STRESS = "stress"
    CARDIOVASCULAR = "cardiovascular"
    THERMOREG = "thermoreg"
    RESPIRATORY = "respiratory"
    HEPATOBILIARY = "hepatobiliary"
    GASTRIC = "gastric"
    CIRCADIAN = "circadian"


@dataclass(frozen=True)
class MarkerDef:
    id: str
    name: str
    unit: str
    system: System
    typical: float
    # API / frontend (generated into TS — keep in sync via scripts/generate_markers.py)
    ui_system: str
    min: float
    max: float
    color: str
    icon: str


@dataclass(frozen=True)
class SubjectiveSignalDef:
    id: str
    name: str


@dataclass(frozen=True)
class CouplingEdge:
    """A directed connection between modules in the coupling graph.

    sign_prior encodes medical knowledge about the direction of the effect:
    +1 means the source marker promotes/increases the target's activity,
    -1 means it suppresses/decreases it. This is used for initialization
    and regularization, not as a hard constraint.
    """
    source_module: str
    source_marker: str
    target_module: str
    sign_prior: int


MARKERS = [
    # Metabolic (indices 0-6): blood chemistry + hepatic glucose output (latent flux)
    MarkerDef(
        "glucose", "Blood Glucose", "mg/dL", System.METABOLIC, 95,
        "metabolic", 40, 400, "#f59e0b", "Droplets",
    ),
    MarkerDef(
        "insulin", "Insulin", "μU/mL", System.METABOLIC, 10,
        "metabolic", 0, 200, "#f97316", "Syringe",
    ),
    MarkerDef(
        "glucagon", "Glucagon", "pg/mL", System.METABOLIC, 70,
        "metabolic", 0, 500, "#eab308", "FlaskConical",
    ),
    MarkerDef(
        "ffa", "Free Fatty Acids", "mmol/L", System.METABOLIC, 0.5,
        "metabolic", 0, 3, "#d97706", "Flame",
    ),
    MarkerDef(
        "bhb", "β-Hydroxybutyrate", "mmol/L", System.METABOLIC, 0.1,
        "metabolic", 0, 10, "#ca8a04", "Zap",
    ),
    MarkerDef(
        "lactate", "Lactate", "mmol/L", System.METABOLIC, 1.0,
        "metabolic", 0, 20, "#a16207", "Activity",
    ),
    MarkerDef(
        "hepatic_output",
        "Hepatic glucose output",
        "mg/kg/min",
        System.METABOLIC,
        2.0,
        "metabolic",
        0,
        12,
        "#b45309",
        "Gauge",
    ),
    # Appetite (indices 7-9): hunger/satiety hormones with mass-action kinetics
    MarkerDef(
        "ghrelin", "Ghrelin", "pg/mL", System.APPETITE, 100,
        "hormonal", 20, 300, "#a78bfa", "Utensils",
    ),
    MarkerDef(
        "leptin", "Leptin", "ng/mL", System.APPETITE, 10,
        "hormonal", 1, 50, "#8b5cf6", "Scale",
    ),
    MarkerDef(
        "glp1", "GLP-1", "pmol/L", System.APPETITE, 10,
        "hormonal", 2, 100, "#7c3aed", "Pill",
    ),
    # Stress (indices 10-11): HPA axis — ACTH drives cortisol; cortisol feeds back
    MarkerDef(
        "cortisol", "Cortisol", "μg/dL", System.STRESS, 12,
        "hormonal", 1, 40, "#6d28d9", "Brain",
    ),
    MarkerDef(
        "acth", "ACTH", "pg/mL", System.STRESS, 30,
        "hormonal", 5, 120, "#5b21b6", "Zap",
    ),
    # Cardiovascular (indices 12-15): vitals with learned dynamics
    MarkerDef(
        "hr", "Heart Rate", "bpm", System.CARDIOVASCULAR, 70,
        "vital", 30, 220, "#f43f5e", "Heart",
    ),
    MarkerDef(
        "hrv", "HRV (RMSSD)", "ms", System.CARDIOVASCULAR, 40,
        "vital", 0, 300, "#e11d48", "HeartPulse",
    ),
    MarkerDef(
        "sbp", "Systolic BP", "mmHg", System.CARDIOVASCULAR, 120,
        "vital", 60, 250, "#be123c", "ArrowUp",
    ),
    MarkerDef(
        "dbp", "Diastolic BP", "mmHg", System.CARDIOVASCULAR, 80,
        "vital", 30, 150, "#9f1239", "ArrowDown",
    ),
    # Thermoregulation (index 16): learned dynamics
    MarkerDef(
        "temp", "Core Temperature", "°C", System.THERMOREG, 37.0,
        "vital", 35, 42, "#3b82f6", "Thermometer",
    ),
    # Respiratory (indices 17-18): learned dynamics
    MarkerDef(
        "rr", "Respiratory Rate", "/min", System.RESPIRATORY, 15,
        "vital", 4, 40, "#6366f1", "Wind",
    ),
    MarkerDef(
        "spo2", "SpO₂", "%", System.RESPIRATORY, 98,
        "vital", 70, 100, "#8b5cf6", "Percent",
    ),
    # Slow-timescale internal state in the metabolic module (iter 55+).
    # Unobserved (no direct measurement); supervised via cohort specs +
    # physiology rules from training-physiology literature. Indices 19+
    # placed at end of MARKERS so other markers' indices are preserved.
    # marker_type="internal" signals to UI / scoring that these have no
    # ground truth and should be skipped in observation-driven losses.
    # See docs/multi-timescale-plan.md.
    #
    # Iter 56: the iter-55 lumped `glycogen_pool` (500 g, τ ≈ 10 d) could
    # not express a −60 g / 1-day fast delta — one cons_scale cannot
    # serve both the fast-depleting liver pool and the slow muscle pool.
    # Split by tissue (anatomy as structure): liver_glycogen is the
    # overnight-depleting fast pool (τ ≈ 1 d); muscle_glycogen is the
    # slow exercise-coupled reservoir (τ ≈ weeks; chronic-exercise
    # north star).
    MarkerDef(
        "liver_glycogen",
        "Liver glycogen",
        "g",
        System.METABOLIC,
        100.0,
        "internal",
        0,
        150,
        "#92400e",
        "Battery",
    ),
    MarkerDef(
        "muscle_glycogen",
        "Muscle glycogen",
        "g",
        System.METABOLIC,
        400.0,
        "internal",
        0,
        600,
        "#b45309",
        "Battery",
    ),
    MarkerDef(
        "mitochondrial_capacity",
        "Mitochondrial capacity",
        "× pop. mean",
        System.METABOLIC,
        1.0,
        "internal",
        0,
        3,
        "#78350f",
        "Atom",
    ),
    # First HPA stage. Circadian drive, sleep, hypoglycaemia and activity
    # enter CRH; ACTH tracks CRH; cortisol tracks ACTH. Simulated in the
    # teacher — not a padded typical.
    MarkerDef(
        "crh",
        "CRH",
        "pg/mL",
        System.STRESS,
        100.0,
        "internal",
        0,
        500,
        "#9f1239",
        "Wave",
    ),
    # Lagged remote insulin, signed: xa low-passes (I − Ib)/10. Sub-basal
    # insulin withdraws a bounded share of disposal. Fasting equilibrium 0.
    MarkerDef(
        "insulin_action",
        "Insulin action (remote)",
        "a.u.",
        System.METABOLIC,
        0.0,
        "internal",
        -5,
        5,
        "#c2410c",
        "Timer",
    ),
    # --- Hepatobiliary (iter 95) -------------------------------------------
    # The enterohepatic circulation, entered at the MEDIATOR rather than at the
    # damage readouts. Full design + sourced anchors: docs/iter95-biliary-anchors.md.
    #
    #   meal lipid/protein -> [cck] -gate-> [gallbladder_bile] -> [intestinal_bile]
    #                              ^                                     |
    #                     canalicular export                    ileal reabsorption ~95%
    #                              |                                     v
    #                        hepatocyte <----- portal return ------------+
    #                              |
    #                     first-pass extraction -> spillover -> [bile_acids]
    #
    # Why here and not at ALP/GGT/ALT/bilirubin: those are damage and obstruction
    # readouts, and with no injury or obstruction in the state vector they would ship
    # as constants — and the iter-94 ruler finding is precisely that the gate cannot
    # tell a constant from a simulator. Cholestasis IS failure of canalicular export,
    # so modelling that step explicitly means the enzymes later hang off impairment of
    # a step that already exists instead of needing a driver bolted on.
    #
    # Appended at the tail (mirrors crh iter-69 / insulin_action iter-89) so all prior
    # marker indices are preserved.
    MarkerDef(
        # Duodenal I-cell secretion in response to intraluminal fat and protein — which
        # is why the gut module's EXISTING lipid and amino appearance channels are the
        # stimulus and no new model input is needed. Fasting 0.8-1.2 pmol/L, peak
        # 6.5-7.1 within ~10 min of a mixed meal, ~3.5 at 30 min, elevated 3-5 h.
        "cck", "Cholecystokinin", "pmol/L", System.HEPATOBILIARY, 1.0,
        "internal", 0, 30, "#65a30d", "Zap",
    ),
    MarkerDef(
        # The axis's one genuine POOL. Content in mmol rather than volume in mL: the
        # gallbladder concentrates bile ~10x, so content is what conserves around the
        # loop, and the two are interchangeable up to a concentration constant.
        # Contraction is a GATE computed from cck, not a state — see
        # docs/iter95-proposal.md 3.2.1 for why the reverse parameterisation is wrong
        # (you cannot empty a gallbladder twice). Ejection fraction is DERIVED and
        # scored against the >=35-38% HIDA threshold.
        "gallbladder_bile", "Gallbladder bile acids", "mmol",
        System.HEPATOBILIARY, 4.0,
        "internal", 0, 12, "#4d7c0f", "Droplet",
    ),
    MarkerDef(
        # Carries the transit delay AND the 95%/5% reabsorption split. This state is
        # what makes the CCK-peak-at-10-min vs serum-peak-at-75-120-min gap a
        # CONSEQUENCE of transport in series rather than a fitted lag constant, and it
        # turns reabsorption efficiency into a mass balance rather than a number.
        "intestinal_bile", "Intestinal bile acids", "mmol",
        System.HEPATOBILIARY, 1.0,
        "internal", 0, 10, "#3f6212", "ArrowDownUp",
    ),
    MarkerDef(
        # The observable. Fasting reference 4.4-14.1 umol/L, postprandial 4.7-20.2,
        # rise beginning within 30 min and peaking 75-120 min. Only a small spillover
        # of the portal return escapes hepatic first-pass extraction — which is exactly
        # why impaired canalicular export raises it.
        "bile_acids", "Serum total bile acids", "µmol/L",
        System.HEPATOBILIARY, 6.0,
        "metabolic", 0, 100, "#a3e635", "Waves",
    ),
    # Energy store the PRD north-star (weeks–months) actually needs. Leptin
    # reads it; a eucaloric day is near-neutral and a fast draws it down.
    MarkerDef(
        "fat_mass", "Fat mass", "kg", System.METABOLIC, 18.0,
        "internal", 4, 60, "#78350f", "Scale",
    ),
    # 4 h low-pass of insulin (Saad 1998). Plasma leptin clears in ~30 min;
    # this is the slow target, not a slow species.
    MarkerDef(
        "insulin_slow", "Insulin (slow)", "μU/mL", System.APPETITE, 10.0,
        "internal", 0, 80, "#c2410c", "Timer",
    ),
    # Delayed-proportional insulin secretion (Toffolo & Cobelli). Tracks (G − Gb)+
    # with τ = 40 min. Fasting equilibrium is 0, so a checkpoint that predates the
    # marker pads to the right value. Not a concentration of insulin.
    MarkerDef(
        "insulin_potentiator", "Insulin potentiator", "mg/dL", System.METABOLIC, 0.0,
        "internal", 0, 200, "#ea580c", "Timer",
    ),
    # Sympathoadrenal arm. Appended so earlier indices stay put; a short
    # checkpoint state pads with these typicals (resting tone, resting
    # epinephrine).
    MarkerDef(
        "sns_tone", "Sympathetic tone", "fraction", System.STRESS, 0.20,
        "internal", 0, 1, "#7c3aed", "Activity",
    ),
    MarkerDef(
        "epinephrine", "Epinephrine", "pg/mL", System.STRESS, 30.0,
        "internal", 0, 1500, "#db2777", "Zap",
    ),
    # The stomach. Empty at rest. A meal adds grams; they leave at one
    # shared calorie rate (pulse/gastric.py). Appended so earlier indices
    # stay put.
    MarkerDef(
        "gastric_carb", "Gastric carbohydrate", "g", System.GASTRIC, 0.0,
        "internal", 0, 200, "#b45309", "Wheat",
    ),
    MarkerDef(
        "gastric_protein", "Gastric protein", "g", System.GASTRIC, 0.0,
        "internal", 0, 150, "#a16207", "Beef",
    ),
    MarkerDef(
        "gastric_fat", "Gastric fat", "g", System.GASTRIC, 0.0,
        "internal", 0, 150, "#854d0e", "Droplet",
    ),
    # The clock. Phase is hours ahead of the wall clock (a later sleeper is
    # positive). Debt is the shortfall against an 8 h night; during the night
    # itself the state counts hours slept, as a negative number, and becomes
    # the shortfall at 09:00. Appended so earlier indices stay put.
    MarkerDef(
        "circ_phase_offset", "Circadian phase", "h", System.CIRCADIAN, 0.0,
        "internal", -6, 6, "#6366f1", "Clock",
    ),
    MarkerDef(
        "sleep_debt", "Sleep debt", "h", System.CIRCADIAN, 0.0,
        "internal", -16, 16, "#312e81", "Moon",
    ),
    # GIP. Appended so earlier indices stay put. Basal matches GLP-1's
    # 10 pmol/L; the meal scale is the Vollmer ratio, not an absolute peak.
    MarkerDef(
        "gip", "GIP", "pmol/L", System.APPETITE, 10.0,
        "hormonal", 0, 150, "#d946ef", "Candy",
    ),
    # A leaky integral of activity above rest (tens of minutes), read by the heart-rate
    # path through a learned gain that starts at zero. Appended so earlier indices stay put.
    # In the activity scale of the model: 1.0 is the level of a hard steady bout.
    MarkerDef(
        "hr_slow", "Post-exercise heart-rate drive", "activity", System.CARDIOVASCULAR, 0.0,
        "internal", 0, 2, "#be123c", "HeartPulse",
    ),
    # C-peptide. Equimolar with pre-hepatic beta-cell insulin secretion, negligible
    # hepatic extraction, renal clearance with t1/2 ~23 min (Van Cauter 1992).
    # Appended so earlier indices stay put.
    MarkerDef(
        "c_peptide", "C-peptide", "pmol/L", System.METABOLIC, 500.0,
        "metabolic", 0, 5000, "#0284c7", "Syringe",
    ),
    # Enterocyte / thoracic-duct chylomicron triglyceride transit pool (g of dietary fat).
    MarkerDef(
        "chylomicron_tg", "Chylomicron triglyceride pool", "g", System.METABOLIC, 0.0,
        "internal", 0, 150, "#ca8a04", "Droplet",
    ),
    # Plasma total triglycerides (VLDL + chylomicrons), mmol/L (triolein MW 885.43 g/mol).
    MarkerDef(
        "triglycerides", "Triglycerides", "mmol/L", System.METABOLIC, 1.1,
        "metabolic", 0, 15, "#eab308", "Droplets",
    ),
    # Beta-cell readily releasable insulin granule pool (fraction of basal pool; 1 at fasting).
    MarkerDef(
        "beta_rrp", "Beta-cell readily releasable pool", "fraction", System.METABOLIC, 1.0,
        "internal", 0, 2, "#0ea5e9", "Sparkles",
    ),
    # Plasma glycerol (mmol/L): 1:3 stoichiometry with triglyceride lipolysis FFA release.
    MarkerDef(
        "glycerol", "Glycerol", "mmol/L", System.METABOLIC, 0.07,
        "metabolic", 0, 2, "#f59e0b", "Droplet",
    ),
    # Plasma norepinephrine (pg/mL): sympathetic nerve-terminal spillover driven by sns_tone.
    MarkerDef(
        "norepinephrine", "Norepinephrine", "pg/mL", System.STRESS, 250.0,
        "stress", 0, 6000, "#dc2626", "Zap",
    ),
]

STATE_DIM = len(MARKERS)
# iter 60: widened 32->64 after glp1/ghrelin collapsed to the population mean. But the REAL
# fix in that iter was widening the AppetiteModule's PROJECTION (6 -> 16 dims); the shared
# embedding was widened alongside it, and that half was never needed.
#
# Iter 91: back to 32, because the shared embedding is the SIZE OF THE INVERSE PROBLEM.
# Calibration finds a new person by solving for this vector from their observations. A
# calibration window supplies ~5 markers x ~10 check-ins ~= 50 numbers. With 64 unknowns the
# system is UNDERDETERMINED -- infinitely many embeddings explain the same data -- and that is
# exactly what we measure: the recovered embedding is orthogonal to the truth (cos ~= 0) while
# fitting the observations, and Gb recovery is worse than predicting the population mean.
#
# The extra dimensions buy nothing. Measured (SetpointSupervisionSignal fitting 10 patients'
# Gb/HR0/SBP0/DBP0 to convergence, module projections unchanged):
#     EMB_DIM   glucose_mae   hr_mae   sbp_mae   dbp_mae
#        64        0.006       0.020     0.908     0.274
#        32        0.013       0.027     0.870     0.285   <-- same fit, half the unknowns
#        24        0.008       0.029     1.071     0.324
# So dims 33-64 are free parameters the observations cannot pin down: pure underdetermination
# with no capacity benefit. This is also what the teacher says -- it generates each patient from
# TWO latent axes (insulin-resistance, fitness) plus per-parameter noise, so the true patient
# manifold is low-dimensional.
#
# Module capacity is UNCHANGED: the per-module projections (EMBEDDING_DIM -> {gut 16,
# metabolic 20, appetite 16, stress 12, cardiovascular 16, thermoreg 8, respiratory 8}) keep
# their widths, so iter-60's actual fix survives intact.
EMBEDDING_DIM = 32
# Iter 97: [sin, cos, sin 2x, cos 2x] of the 24 h clock. The linear `(t_hours-12)/12` ramp
# is gone — it was a sawtooth (+1 -> -1 at midnight) that put a vector-field jump of
# -116 bpm/h on HR and -9 C/h on temperature across 00:00 (review 2026-09-04, item 3.1).
# The second harmonic is what lets a module express a dawn ASYMMETRY (a rise that is
# steeper than the fall) without a discontinuity. See modules/base.py:compute_time_features.
TIME_FEATURES_DIM = 4

# Glucose space (iter 97). The teacher's carbohydrate kernel is mass-conserving
# in this unit: one gram of ingested carbohydrate integrates to MG_DL_PER_G of
# glucose appearance over all time (Bergman V_G 1.85 dL/kg, 70 kg). The student's
# gut kernel initializes its per-gram gain at the same constant and the metabolic
# module divides by it to recover grams for its carbon ledger, so a gram eaten, a
# gram stored as glycogen and a mg/dL in blood are the same carbon in BOTH models.
# Defined here (not in the teacher) so modules never import knowledge code.
BODY_MASS_KG = 70.0
VG_DL_PER_KG = 1.85
VG_DL = BODY_MASS_KG * VG_DL_PER_KG          # 129.5 dL
MG_DL_PER_G = 1000.0 / VG_DL                 # 7.72 mg/dL per gram

# Gut module outputs (not part of the ODE state)
GUT_OUTPUT_DIM = 4  # glucose_appearance, lipid_appearance, amino_appearance, nutrient_flag
# Duodenal delivery (gastric emptying), g/min: fat, protein, carbohydrate.
DUODENAL_DIM = 3

# What a meal can say beyond its three grams (``corpus/README.md``, "What a meal says"):
# the controlled vocabularies of ``knowledge.cohort_types.MealDetails``. Defined here so
# the gut's meal reader (``modules/food.py``) can lay out its features without importing
# knowledge code.
FAT_TYPES: tuple[str, ...] = ("saturated", "monounsaturated", "polyunsaturated")
PROTEIN_SOURCES: tuple[str, ...] = (
    "whey", "casein", "dairy", "soy", "plant", "egg", "meat", "fish", "mixed", "other",
)
MEAL_FORMS: tuple[str, ...] = ("liquid", "solid", "mixed")

GUT_CHANNEL_IDS: tuple[str, ...] = (
    "gut.glucose_appearance",
    "gut.lipid_appearance",
    "gut.amino_appearance",
    "gut.nutrient_flag",
)
DUODENAL_CHANNEL_IDS: tuple[str, ...] = (
    "duodenal.fat",
    "duodenal.protein",
    "duodenal.carb",
)
GUT_CHANNEL_INDEX = {ch: i for i, ch in enumerate(GUT_CHANNEL_IDS)}
DUODENAL_CHANNEL_INDEX = {ch: i for i, ch in enumerate(DUODENAL_CHANNEL_IDS)}

MARKER_IDS = [m.id for m in MARKERS]
MARKER_INDEX = {m.id: i for i, m in enumerate(MARKERS)}


@dataclass(frozen=True)
class ObservableDef:
    """A quantity a paper measures that is not a state of the ODE.

    The clamp's glucose infusion rate, the urine, the gas a mouthpiece collects.
    Each is computed by the law of the module named here, from the state and the
    protocol of one minute; nothing integrates it. An evidence item reads it the
    way it reads a marker: column ``SERIES_INDEX[id]`` of an observed trajectory,
    which is the state with every observable appended.
    """

    id: str
    name: str
    unit: str
    module: str


OBSERVABLES: tuple[ObservableDef, ...] = (
    # Open-loop IV glucose plus the clamp's proportional infusion.
    ObservableDef("glucose_infusion_rate", "Glucose infusion rate", "mg/kg/min", "metabolic"),
    # Tracer Rd: obligatory, insulin-dependent and exercise uptake. Urine is its own line.
    ObservableDef("glucose_disposal", "Glucose disposal", "mg/kg/min", "metabolic"),
    ObservableDef("urinary_glucose", "Urinary glucose", "mg/min", "metabolic"),
    ObservableDef("vo2", "Oxygen uptake", "mL/min", "metabolic"),
    ObservableDef("vco2", "Carbon dioxide output", "mL/min", "metabolic"),
    ObservableDef("rq", "Respiratory quotient", "ratio", "metabolic"),
    ObservableDef("energy_expenditure", "Energy expenditure", "kcal/min", "metabolic"),
    ObservableDef("lipolysis", "Lipolysis", "mmol/L/min", "metabolic"),
    # Gluconeogenesis' share of glucose released into plasma. Landau 1996
    # measures this fraction; hepatic_output is only the sum.
    ObservableDef("gng_fraction", "Gluconeogenic fraction of glucose production", "fraction", "metabolic"),
    # Share of the fat that left the stomach which is absorbed. 1 at the
    # resting bile content; Borgström's floor when a fistula drains it.
    ObservableDef("fat_absorption", "Fat absorption", "fraction", "metabolic"),
    # Tracer RaO: the rate at which ingested glucose reaches the plasma (the gut's glucose
    # appearance less the share the liver and muscle keep as glycogen on the way), per kg.
    ObservableDef("oral_glucose_appearance", "Oral glucose appearance", "mg/kg/min", "metabolic"),
    # Pre-hepatic beta-cell insulin secretion rate (equimolar with C-peptide secretion).
    ObservableDef("insulin_secretion_rate", "Insulin secretion rate", "pmol/kg/min", "metabolic"),
    # Systemic metabolic clearance rate of insulin (k_ins * V_I).
    ObservableDef("insulin_clearance", "Insulin clearance", "mL/kg/min", "metabolic"),
    # Tracer RaT: total endogenous + oral glucose appearance into plasma (excluding IV infusion).
    ObservableDef("glucose_appearance", "Total glucose appearance", "mg/kg/min", "metabolic"),
    # Frayn (1983) non-protein indirect calorimetry stoichiometry from vo2/vco2.
    ObservableDef("carbohydrate_oxidation_rate", "Carbohydrate oxidation rate", "g/min", "metabolic"),
    ObservableDef("fat_oxidation_rate", "Fat oxidation rate", "g/min", "metabolic"),
    # Derived arterial pressure and cardiac hemodynamics from HR, SBP, DBP, and activity.
    ObservableDef("mean_arterial_pressure", "Mean arterial pressure", "mmHg", "cardiovascular"),
    ObservableDef("pulse_pressure", "Pulse pressure", "mmHg", "cardiovascular"),
    ObservableDef("stroke_volume", "Stroke volume", "mL", "cardiovascular"),
    ObservableDef("cardiac_output", "Cardiac output", "L/min", "cardiovascular"),
    # Unbound free cortisol fraction in saliva via CBG binding equilibrium (Coolens 1987).
    ObservableDef("salivary_cortisol", "Salivary cortisol", "nmol/L", "stress"),
    # Alveolar + dead-space ventilation (West Ch. 2) from metabolic VCO2 and respiratory rate.
    ObservableDef("minute_ventilation", "Minute ventilation", "L/min", "respiratory"),
    ObservableDef("tidal_volume", "Tidal volume", "L", "respiratory"),
)
OBSERVABLE_IDS: tuple[str, ...] = tuple(o.id for o in OBSERVABLES)
OBSERVABLE_DIM = len(OBSERVABLES)
# Every series an evidence item can read: the markers, then the observables.
SERIES_INDEX: dict[str, int] = {
    **MARKER_INDEX,
    **{o.id: STATE_DIM + i for i, o in enumerate(OBSERVABLES)},
}


def is_observable(series_id: str) -> bool:
    return series_id in SERIES_INDEX and series_id not in MARKER_INDEX

NORM_CENTER = [m.typical for m in MARKERS]

NORM_SCALE = [
    30.0,   # glucose: ±30 mg/dL during meals
    10.0,   # insulin: ±10 μU/mL during meals
    20.0,   # glucagon: ±20 pg/mL
    0.2,    # ffa: ±0.2 mmol/L
    # bhb: ±0.5 mmol/L (iter 95; was ±0.05). BHB spans 0.1 mmol/L fed to 1-2 by a 24 h
    # fast and 3-5 in sustained ketosis (Cahill 2006), so ±0.05 was not a typical
    # excursion — it was ~1/20th of one, and it broke two things at once.
    #   1. PHYSIOLOGICAL_MAX = center + 20·NORM_SCALE landed at 1.10 mmol/L — BELOW the
    #      teacher's own 1.315 at a 24 h fast, and far below its 3.505 at 48 h. The
    #      catastrophe clamp sat inside the physiological range, so even a perfect
    #      student would have been clipped. It is now 10.1.
    #   2. Every metabolic head reads the whole module state, normalized. At ±0.05 a
    #      ketotic BHB is z ≈ +24 while every other species lives in z ∈ [-2, +2], so a
    #      WORKING bhb would have driven every head's tanh layers into saturation. This
    #      was invisible only because bhb was frozen at typical (the absorbing floor —
    #      see modules/base.py:MassActionModule); fixing that floor without fixing this
    #      scale would have traded one failure for another.
    # Note this also reduces bhb's weight in every NORM_SCALE-normalized loss by 10x.
    # That is the point: at ±0.05 a 1.2 mmol/L residual counted as 24 z-units, dominating
    # the distillation objective for a marker that could not move at all.
    0.5,    # bhb: ±0.5 mmol/L
    0.3,    # lactate: ±0.3 mmol/L
    1.2,    # hepatic_output: endogenous appearance flux (not directly measured)
    40.0,   # ghrelin: ±40 pg/mL (preprandial rise/postprandial drop)
    3.0,    # leptin: ±3 ng/mL (slow circadian variation)
    15.0,   # glp1: ±15 pmol/L (postprandial spikes)
    8.0,    # cortisol: ±8 μg/dL (circadian range)
    18.0,   # acth: ±18 pg/mL (circadian + stress)
    10.0,   # hr: ±10 bpm
    15.0,   # hrv: ±15 ms
    10.0,   # sbp: ±10 mmHg
    8.0,    # dbp: ±8 mmHg
    0.3,    # temp: ±0.3 °C
    3.0,    # rr: ±3 /min
    1.5,    # spo2: ±1.5%
    60.0,   # liver_glycogen: ±60 g (typical ~100 g; ~16h fast depletes ~60 g of the liver pool)
    100.0,  # muscle_glycogen: ±100 g (typical ~400 g; rest-preserved over 1-day fast, depletes with exercise)
    0.3,    # mitochondrial_capacity: ±0.3 (typical=1.0; 8w training adds ~30%, so ±0.3 covers training-induced range)
    40.0,   # crh: ±40 pg/mL (typical=100; latent first stage of HPA cascade, circadian + stress amplitude)
    1.0,    # insulin_action: lagged (I − Ib)/10, signed; fasting equilibrium 0
    # --- Hepatobiliary (iter 95). Each is a TYPICAL EXCURSION, not a reference range:
    # the iter-95 bhb lesson is that a NORM_SCALE far below the marker's real swing puts
    # the catastrophe clamp inside physiology and drives every head's tanh into
    # saturation once the marker actually moves.
    2.0,    # cck: ±2 pmol/L (typical 1.0; postprandial peak 6.5-7.1, so a meal is ~+3σ)
    1.5,    # gallbladder_bile: ±1.5 mmol (typical 4.0; a >=35% ejection is ~-1σ)
    1.0,    # intestinal_bile: ±1.0 mmol (typical 1.0; fills to several mmol after emptying)
    4.0,    # bile_acids: ±4 µmol/L (typical 6.0; fasting interval 4.4-14.1, postprandial to 20.2)
    3.0,    # fat_mass: ±3 kg (weeks-scale; a 24 h fast is ~0.2 kg)
    10.0,   # insulin_slow: same excursion as insulin, lagged
    30.0,   # insulin_potentiator: tracks (G − Gb)+; a meal excursion, not a basal
    0.25,   # sns_tone: rest 0.2, a moderate bout is about +2σ
    100.0,  # epinephrine: rest 30 pg/mL, a moderate bout is a few hundred
    25.0,   # gastric_carb: a meal is a few tens of grams
    20.0,   # gastric_protein
    20.0,   # gastric_fat
    2.0,    # circ_phase_offset: a couple of hours is the shift a few nights make
    4.0,    # sleep_debt: one restricted night (Donga 2010) is 4 h
    15.0,   # gip: ±15 pmol/L, the same meal scale as GLP-1
    0.25,   # hr_slow: a bout at activity 0.5 for a tau leaves about 0.3
    500.0,  # c_peptide: ±500 pmol/L (fasting ~500, postprandial peak ~1500-2500)
    20.0,   # chylomicron_tg: ±20 g dietary fat in lymphatic transit
    0.6,    # triglycerides: ±0.6 mmol/L (fasting ~1.1, postprandial rise +0.5..+1.0)
    0.5,    # beta_rrp: ±0.5 fraction of basal readily releasable granule pool
    0.05,   # glycerol: ±0.05 mmol/L (fasting ~0.07, rises with lipolysis during fasting/exercise)
    250.0,  # norepinephrine: ±250 pg/mL (rest ~250, rises 4-10x with exercise/sympathetic stress)
]

# Diagnostic envelopes (lab display, sanity tests). NOT applied by the
# integrator — iter 101 deleted the post-Euler ±Kσ box after a train that
# did not explode. Off-manifold calibration is the embedding leash in
# benchmark.py. SpO₂ stays in (70, 100) by the logit step in euler_step, which
# is a coordinate, not this envelope. insulin_action is signed so its floor
# is below 0.
#
# Anchored to the model's OWN scale (NORM_CENTER ± K·NORM_SCALE), floored at 0
# except insulin_action. K is large because in-distribution liver_glycogen
# reaches ~12 SD. These numbers remain the lab's "how far is far" scale.
PHYSIOLOGICAL_LIMIT_K = 20.0

def _physiological_min(marker: MarkerDef, center: float, scale: float) -> float:
    if marker.id == "spo2":
        return 70.0
    if marker.id in ("insulin_action", "circ_phase_offset", "sleep_debt"):
        return center - PHYSIOLOGICAL_LIMIT_K * scale
    return max(0.0, center - PHYSIOLOGICAL_LIMIT_K * scale)


def _physiological_max(marker: MarkerDef, center: float, scale: float) -> float:
    if marker.id == "spo2":
        return 100.0
    return center + PHYSIOLOGICAL_LIMIT_K * scale


PHYSIOLOGICAL_MIN = [
    _physiological_min(m, c, s)
    for m, c, s in zip(MARKERS, NORM_CENTER, NORM_SCALE)
]
PHYSIOLOGICAL_MAX = [
    _physiological_max(m, c, s)
    for m, c, s in zip(MARKERS, NORM_CENTER, NORM_SCALE)
]

# Which markers belong to each module (as indices into the state vector)
MODULE_MARKER_INDICES: dict[str, list[int]] = {}
for system in System:
    MODULE_MARKER_INDICES[system.value] = [
        i for i, m in enumerate(MARKERS) if m.system == system
    ]

MODULE_MARKER_IDS: dict[str, list[str]] = {
    system: [MARKERS[i].id for i in indices]
    for system, indices in MODULE_MARKER_INDICES.items()
}

# Anatomy as a coupling layout. `model.forward` assembles each module's
# coupling vector from this table — it is not a comment. Channels that are
# not ODE markers (gut.*, duodenal.*) are the absorption clocks.
MODULE_COUPLING_CHANNELS: dict[str, tuple[str, ...]] = {
    "metabolic": GUT_CHANNEL_IDS + (
        "cortisol", "glp1", "epinephrine", "sleep_debt", "gip", "duodenal.protein",
        "intestinal_bile",
    ),
    "appetite": (
        "insulin", "duodenal.fat", "duodenal.protein", "duodenal.carb",
        "fat_mass", "gut.glucose_appearance", "circ_phase_offset",
    ),
    "stress": ("glucose", "cortisol", "circ_phase_offset"),
    "cardiovascular": (
        "cortisol", "temp", "glucose", "insulin", "gut.glucose_appearance",
        "sns_tone", "circ_phase_offset",
    ),
    "thermoreg": (
        "gut.glucose_appearance", "gut.lipid_appearance", "gut.amino_appearance", "cortisol",
        "intestinal_bile", "sns_tone", "circ_phase_offset",
    ),
    # The breaths/min above RR₀ are the gas ledger's rise. The lung adds
    # that number; a meal channel here would be a second copy of it.
    "respiratory": (),
    "hepatobiliary": ("duodenal.fat", "duodenal.protein"),
    "gastric": (),
    "circadian": (),
}

_MARKER_SYSTEM = {m.id: m.system.value for m in MARKERS}

# Sign of a marker→module edge. Used to build COUPLING_GRAPH from the layout
# above; the training prior registry is the magnitude source of truth.
_COUPLING_SIGN: dict[tuple[str, str], int] = {
    ("cortisol", "metabolic"): +1,
    ("glp1", "metabolic"): +1,
    ("epinephrine", "metabolic"): +1,
    ("insulin", "appetite"): -1,
    ("fat_mass", "appetite"): +1,
    ("glucose", "stress"): -1,
    ("cortisol", "stress"): -1,
    ("cortisol", "cardiovascular"): +1,
    ("temp", "cardiovascular"): +1,
    ("glucose", "cardiovascular"): +1,
    ("insulin", "cardiovascular"): +1,
    ("sns_tone", "cardiovascular"): +1,
    ("cortisol", "thermoreg"): +1,
    ("sns_tone", "thermoreg"): +1,
}

COUPLING_GRAPH = [
    CouplingEdge(
        _MARKER_SYSTEM[channel], channel, target,
        _COUPLING_SIGN.get((channel, target), 0),
    )
    for target, channels in MODULE_COUPLING_CHANNELS.items()
    for channel in channels
    if channel in _MARKER_SYSTEM
]

# Training observation intervals (minutes between samples)
OBS_INTERVALS = {
    "glucose": 5,
    "insulin": 120,
    "glucagon": 120,
    "ffa": 120,
    "bhb": 60,
    "lactate": 60,
    "hepatic_output": 120,
    "ghrelin": 60,
    "leptin": 360,
    "glp1": 60,
    "cortisol": 60,
    "acth": 60,
    "hr": 1,
    "hrv": 1,
    "sbp": 30,
    "dbp": 30,
    "temp": 15,
    "rr": 5,
    "spo2": 5,
}

SUBJECTIVE_SIGNALS = [
    SubjectiveSignalDef("hungry", "Feeling Hungry"),
    SubjectiveSignalDef("full", "Feeling Full"),
    SubjectiveSignalDef("stressed", "Feeling Stressed"),
    SubjectiveSignalDef("tired", "Feeling Tired"),
    SubjectiveSignalDef("shaky", "Feeling Shaky"),
]
