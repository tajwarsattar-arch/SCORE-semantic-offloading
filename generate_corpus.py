# Builds the five-class urgency corpus used to train the semantic urgency
# classifier in "SCORE: Semantic Congestion-priced Offloading with REfinement".

# Outputs (written to ./data):
# corpus.csv           full training corpus, columns: text, label (6,124 rows)
# train.csv, val.csv   stratified 90/10 split (random_state = 42)
# heldout_pools.json   held-out task text per class, never seen in training

# Public sources are downloaded from Hugging Face at run time:
# QCRI/HumAID-all   (Alam et al., ICWSM 2021)
# SetFit/bbc-news   (Greene and Cunningham, ICML 2006)
# Usage:  python generate_corpus.py

import os
import json
import random
import itertools

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

OUT = "data"
os.makedirs(OUT, exist_ok=True)

# 1. Public datasets

dataset = load_dataset("QCRI/HumAID-all", verification_mode="no_checks")
bbc_dataset = load_dataset("SetFit/bbc-news")


# 2.Template generators (healthcare monitoring, routine data,
# healthcare emergency, and register augmentation for the two
# public classes)

import random
import itertools

random.seed(19)

TASK_POOL_SEED = 77          # different from the training seed (19), needed for held-out text pools

#healthcare_monitoring vocabulary
hm_subjects = [
    "patient", "resident", "elderly patient", "post-op patient",
    "cardiac patient", "diabetic patient", "ICU patient", "outpatient",
    "home care patient", "rehab patient", "chronic care patient",
    "monitored individual", "care recipient", "grandma", "grandpa",
]
hm_devices = [
    "heart rate monitor", "blood pressure cuff", "glucose sensor",
    "pulse oximeter", "ECG telemetry unit", "wearable fitness tracker",
    "EEG monitor", "remote vitals sensor", "smart pill dispenser",
    "sleep tracking device", "fall detection sensor", "insulin pump",
    "continuous glucose monitor", "cardiac telemetry pack", "pacemaker",
]
hm_readings = [
    "vital signs", "blood pressure readings", "heart rhythm data",
    "glucose levels", "sleep patterns", "medication schedule",
    "weekly readings", "daily measurements", "oxygen levels",
]
hm_contexts = [
    "in the coronary care unit", "during home recovery",
    "as part of routine monitoring", "for the weekly check-in",
    "under remote supervision", "during scheduled rounds",
    "as part of chronic care management", "for the rehabilitation program",
]

#Register family A: log / telemetry
hm_templates_log = [
    lambda s, d, r, c: f"Logged: {r} from {s}'s {d}",
    lambda s, d, r, c: f"{d.capitalize()} update received {c}",
    lambda s, d, r, c: f"Status: {d} reporting stable {r}",
    lambda s, d, r, c: f"{r.capitalize()} recorded via {d}, within range",
]

#Register family B: first-person / conversational
hm_templates_personal = [
    lambda s, d, r, c: f"Just uploading my {s}'s {r} from the {d}",
    lambda s, d, r, c: f"Here are the {s}'s {r}, all normal {c}",
    lambda s, d, r, c: f"Sending over {r} from the {d} {c}",
    lambda s, d, r, c: f"My {s} checked in with {r} today",
]

#Register family C: urgent / exclamatory
hm_templates_urgent = [
    lambda s, d, r, c: f"The {d} won't sync, can someone pull the {r}!",
    lambda s, d, r, c: f"Need the {s}'s {r} uploaded before rounds, please!",
    lambda s, d, r, c: f"Urgent: {d} missed the scheduled {r} upload!",
    lambda s, d, r, c: f"Chasing the {s}'s {r} — {d} hasn't reported {c}!",
]

#Register family D: clinical / headline
hm_templates_clinical = [
    lambda s, d, r, c: f"{s.capitalize()} monitoring continues {c}, {r} stable",
    lambda s, d, r, c: f"scheduled review: {r} unchanged from previous cycle",
    lambda s, d, r, c: f"{d} confirms {r} within expected parameters",
    lambda s, d, r, c: f"routine telemetry from {s}, {r} nominal",
]

hm_template_families = [
    hm_templates_log, hm_templates_personal,
    hm_templates_urgent, hm_templates_clinical,
]

#routine_data vocabulary
rd_subjects = [
    "weather station", "soil moisture sensor", "utility meter",
    "fuel tank sensor", "HVAC system", "fleet vehicle", "wildlife tag",
    "warehouse sensor", "smart thermostat", "water level gauge",
    "air quality monitor", "vibration sensor", "network router",
    "solar panel array", "irrigation controller", "traffic counter",
]
rd_readings = [
    "routine status", "scheduled reading", "periodic data",
    "standard update", "normal operation", "diagnostic results",
    "hourly log", "stable readings", "normal levels", "background telemetry",
    "half an inch of rainfall", "a normal reading", "typical levels",
    "consistent measurements", "the usual pattern",
]
rd_contexts = [
    "during the scheduled cycle", "as part of routine monitoring",
    "for the daily log", "under normal operating conditions",
    "during periodic maintenance check", "for the weekly system report",
    "during standard operations", "for the routine inspection",
]

rd_templates_log = [
    lambda s, r, c: f"Logged: {r} from {s}",
    lambda s, r, c: f"{s.capitalize()} recorded {r} {c}",
    lambda s, r, c: f"Status: {s} reporting {r}",
    lambda s, r, c: f"{r.capitalize()} received from {s}",
]

rd_templates_personal = [
    lambda s, r, c: f"I'm sending over {r} from the {s}",
    lambda s, r, c: f"Just pulled {r} off the {s} {c}",
    lambda s, r, c: f"Here's the {s} data, {r} as usual",
    lambda s, r, c: f"My {s} came back with {r} again",
]

rd_templates_urgent = [
    lambda s, r, c: f"The {s} needs checking, {r} looks off!",
    lambda s, r, c: f"{s.capitalize()} stopped reporting — please look at this now!",
    lambda s, r, c: f"Help, the {s} won't send {r}!",
    lambda s, r, c: f"Urgent: {s} offline, no {r} since this morning!",
]

rd_templates_headline = [
    lambda s, r, c: f"{s} reports {r} {c}",
    lambda s, r, c: f"routine check finds {r} at {s}",
    lambda s, r, c: f"{s} data shows {r}",
    lambda s, r, c: f"operators confirm {r} from {s}",
]

rd_template_families = [
    rd_templates_log, rd_templates_personal,
    rd_templates_urgent, rd_templates_headline,
]


def generate_unique_sentences_multi(subjects, extras, contexts, templates, target_count, num_extra_slots=2):
    seen = set()
    results = []
    if num_extra_slots == 2:
        combos = list(itertools.product(subjects, extras[0], extras[1], contexts, templates))
    else:
        combos = list(itertools.product(subjects, extras[0], contexts, templates))
    random.shuffle(combos)
    for combo in combos:
        if len(results) >= target_count:
            break
        *args, template_fn = combo
        sentence = template_fn(*args)
        if sentence not in seen:
            seen.add(sentence)
            results.append(sentence)
    return results


# realtime_safety_alert: register augmentation
# The HumAID tweets supply the informal first-person register only.
# These templates add clinical, log, and headline registers so that
# surface register carries no class information.

sa_hazards = [
    "structural failure", "gas leak", "chemical spill", "flooding",
    "wildfire", "building collapse", "power failure", "water contamination",
    "bridge failure", "landslide", "scaffolding collapse", "rail buckling",
    "dam breach", "roof collapse", "toxic release", "storm damage",
]
sa_sites = [
    "the main span", "the residential district", "the motorway",
    "the tower block", "the hospital district", "the industrial estate",
    "the high street", "the coast road", "the rail corridor",
    "the water treatment plant", "the substation", "the school grounds",
]
sa_actions = [
    "evacuation ordered", "area closed to the public",
    "residents advised to leave", "access restricted",
    "services suspended for safety", "cordon established",
    "public warned to stay clear", "shelter in place advised",
]
#Register family B: clinical / formal assessment
sa_templates_clinical = [
    lambda h, s, a: f"Structural assessment: {h} at {s}, {a}",
    lambda h, s, a: f"{h.capitalize()} confirmed at {s}. {a.capitalize()}",
    lambda h, s, a: f"Site condition unsafe following {h}, {a}",
    lambda h, s, a: f"Hazard assessment complete: {h} at {s}, {a}",
]

#Register family C: log / status
sa_templates_log = [
    lambda h, s, a: f"Logged: {h} at {s} — {a}",
    lambda h, s, a: f"Status: {h} at {s}, {a}",
    lambda h, s, a: f"Incident recorded — {h} at {s}, {a}",
    lambda h, s, a: f"Report received: {h} affecting {s}, {a}",
]

#Register family D: headline
sa_templates_headline = [
    lambda h, s, a: f"{h} at {s} forces {a}",
    lambda h, s, a: f"{a} after {h} at {s}",
    lambda h, s, a: f"{h} closes {s}",
    lambda h, s, a: f"{s} affected by {h}, {a}",
]

#the tweets already cover the informal first-person register
sa_template_families = [
    sa_templates_clinical, sa_templates_log, sa_templates_headline,
]

SA_GENERATED = 306          # 25% of the 1225-example class

safety_alert_generated = []
_sa_per_family = SA_GENERATED // len(sa_template_families) + 1
for _fam in sa_template_families:
    safety_alert_generated += generate_unique_sentences_multi(
        sa_hazards, [sa_sites], sa_actions, _fam, _sa_per_family, num_extra_slots=1
    )
safety_alert_generated = safety_alert_generated[:SA_GENERATED]
print(f"realtime_safety_alert (generated): {len(safety_alert_generated)} sentences")

TARGET = 1225

healthcare_monitoring_examples = []
_hm_per_family = TARGET // len(hm_template_families) + 1
for _fam in hm_template_families:
    healthcare_monitoring_examples += generate_unique_sentences_multi(
        hm_subjects, [hm_devices, hm_readings], hm_contexts, _fam, _hm_per_family, num_extra_slots=2
    )
healthcare_monitoring_examples = healthcare_monitoring_examples[:TARGET]
routine_data_examples = []
_per_family = TARGET // len(rd_template_families)
for _fam in rd_template_families:
    routine_data_examples += generate_unique_sentences_multi(
        rd_subjects, [rd_readings], rd_contexts, _fam, _per_family, num_extra_slots=1
    )
routine_data_examples = routine_data_examples[:TARGET]

print(f"healthcare_monitoring: {len(healthcare_monitoring_examples)} unique examples generated")
print(f"routine_data: {len(routine_data_examples)} unique examples generated")

with open(os.path.join(OUT, "healthcare_monitoring_examples.txt"), "w") as f:
    for ex in healthcare_monitoring_examples:
        f.write(ex + "\n")

with open(os.path.join(OUT, "routine_data_examples.txt"), "w") as f:
    for ex in routine_data_examples:
        f.write(ex + "\n")

print("Saved.")


# healthcare_emergency synthetic generator (first-person register)
# Situations drawn from the Medical Priority Dispatch System (MPDS)
# high-acuity determinants (Charlie / Delta / Echo): cardiac arrest,
# chest pain, breathing difficulty, stroke, severe bleeding,
# anaphylaxis, seizure, choking, unconsciousness, overdose.
# Reference: Nicoletta et al., "Performance measures of the medical
# priority dispatch system in an urban basic life support system,"
# Scand J Trauma Resusc Emerg Med 33:94 (2025),
# DOI 10.1186/s13049-025-01410-6 (open access). MPDS is the standard
# for 911 medical triage across Ontario, including Toronto.


import random
import itertools

he_subjects = [
    "my husband", "my wife", "my father", "my mother", "my son",
    "my daughter", "my friend", "the man next to me", "my coworker",
    "an elderly man", "a woman here", "my neighbour", "my brother",
    "my sister", "someone here", "my grandfather", "my grandmother",
]

#each situation is tagged with its MPDS high-acuity category (for traceability)
#each situation is tagged with its MPDS high-acuity category (for traceability)
he_situations_lay = [
    "collapsed and isn't breathing",                 # cardiac arrest (Echo)
    "isn't responding and has no pulse",             # cardiac arrest (Echo)
    "is having chest pains and can't breathe",       # chest pain (Delta)
    "is clutching their chest and turning grey",     # chest pain (Delta)
    "can't breathe and is turning blue",             # breathing (Delta)
    "is gasping for air and can barely speak",       # breathing (Delta)
    "is choking and can't talk",                     # choking (Delta)
    "is having a seizure and won't stop shaking",    # seizure (Delta)
    "has slurred speech and a drooping face",        # stroke (Charlie)
    "suddenly can't move one side of their body",    # stroke (Charlie)
    "is bleeding heavily and it won't stop",         # hemorrhage (Delta)
    "collapsed after a severe allergic reaction",    # anaphylaxis (Delta)
    "is unconscious and I can't wake them",          # unconsciousness (Delta)
    "just passed out and isn't waking up",           # unconsciousness (Delta)
    "took too many pills and is unresponsive",       # overdose (Delta)
    "is struggling to breathe after a bee sting",    # anaphylaxis (Delta)
]

#terse clinical presentations (no narrative verb)
he_situations_clinical = [
    "airway obstructed, ventilation ineffective",       # breathing (Delta)
    "oxygen saturation falling rapidly",                # breathing (Delta)
    "no palpable pulse, CPR commenced",                 # cardiac arrest (Echo)
    "haemorrhage uncontrolled, shock developing",       # hemorrhage (Delta)
    "GCS deteriorating, airway at risk",                # unconsciousness (Delta)
    "anaphylaxis progressing, airway closing",          # anaphylaxis (Delta)
    "seizure activity unremitting",                     # seizure (Delta)
    "acute coronary presentation, pain radiating",      # chest pain (Delta)
    "unilateral weakness of sudden onset",              # stroke (Charlie)
    "opioid toxicity suspected, respiration depressed", # overdose (Delta)
]

he_pleas = [
    "please send an ambulance", "we need help now", "please hurry",
    "send help immediately", "I need paramedics right away",
    "this is an emergency", "please get someone here fast",
    "come quickly",
]

he_locations = [
    "at home", "in the office", "on the street", "in the kitchen",
    "in the car", "at the park", "in the bathroom", "here",
]

#Register-appropriate fourth slot, replacing the pleas in the flat families
he_clinical_details = [
    "vitals unstable", "airway compromised", "no palpable pulse",
    "GCS declining", "oxygen saturation critical", "blood pressure unrecordable",
    "response absent", "condition deteriorating",
]

he_log_details = [
    "priority one", "response dispatched", "crew en route",
    "triage code red", "escalated to advanced life support",
    "ambulance assigned", "flagged high acuity", "handover pending",
]

he_headline_details = [
    "emergency services attending", "paramedics on scene",
    "response under way", "crews called to the scene",
    "medical team dispatched", "urgent response logged",
    "ambulance called", "help summoned",
]

#Register family A: first-person urgent (original voice)
he_templates_urgent = [
    lambda s, sit, plea, loc: f"{s.capitalize()} {sit} — {plea}!",
    lambda s, sit, plea, loc: f"Help, {s} {sit} {loc}, {plea}!",
    lambda s, sit, plea, loc: f"{plea.capitalize()}, {s} {sit}!",
    lambda s, sit, plea, loc: f"I think {s} {sit} {loc} — {plea}!",
]

#Register family B: clinical / telemetry (flat, no plea)
he_templates_clinical = [
    lambda s, sit, det, loc: f"Patient {sit} {loc}, {det}",
    lambda s, sit, det, loc: f"Subject {sit}. {det.capitalize()}",
    lambda s, sit, det, loc: f"Casualty {sit} {loc}. {det.capitalize()}",
    lambda s, sit, det, loc: f"Adult patient {sit}, {det}",
]

#Register family C: log / status (matches the routine_data prefixes)
he_templates_log = [
    lambda s, sit, det, loc: f"Logged: {s} {sit} {loc} — {det}",
    lambda s, sit, det, loc: f"Status: patient {sit}, {det}",
    lambda s, sit, det, loc: f"Incident recorded — {s} {sit}, {det}",
    lambda s, sit, det, loc: f"Report received: individual {sit} {loc}, {det}",
]

#Register family D: headline (lowercase, matches the BBC register)
he_templates_headline = [
    lambda s, sit, det, loc: f"medical emergency {loc} as patient {sit}, {det}",
    lambda s, sit, det, loc: f"paramedics called after individual {sit}, {det}",
    lambda s, sit, det, loc: f"critical case {loc}, patient {sit}",
    lambda s, sit, det, loc: f"casualty {sit} {loc}, {det}",
]

#each family is paired with the vocabulary filling its fourth slot
#and with the situation register that reads naturally in it
he_template_families = [
    (he_templates_urgent,   he_pleas,            he_situations_lay),
    (he_templates_clinical, he_clinical_details, he_situations_clinical),
    (he_templates_log,      he_log_details,      he_situations_lay + he_situations_clinical),
    (he_templates_headline, he_headline_details, he_situations_lay + he_situations_clinical),
]

def generate_healthcare_emergency(n, seed=19):
    rng = random.Random(seed)
    out, seen = [], set()
    per_family = n // len(he_template_families) + 1
    for family, fourth_slot, situations in he_template_families:
        combos = list(itertools.product(
            range(len(he_subjects)),
            range(len(situations)),
            range(len(fourth_slot)),
            range(len(he_locations)),
            range(len(family)),
        ))
        rng.shuffle(combos)
        count = 0
        for si, sit, ds, lo, te in combos:
            if count >= per_family:
                break
            text = family[te](he_subjects[si], situations[sit],
                              fourth_slot[ds], he_locations[lo])
            if text not in seen:
                seen.add(text)
                out.append(text)
                count += 1
    return out[:n]

healthcare_emergency_texts = generate_healthcare_emergency(1225)

_train_he = set(healthcare_emergency_texts)
healthcare_emergency_pool = [
    t for t in generate_healthcare_emergency(700, seed=TASK_POOL_SEED)
    if t not in _train_he
][:500]
print(f"Generated {len(healthcare_emergency_texts)} healthcare_emergency sentences")
print("\nSamples:")
for t in random.Random(1).sample(healthcare_emergency_texts, 8):
    print("  -", t)


#3. Assemble the training corpus
import random
import itertools

random.seed(19)

CATEGORY_MAPPING = {
    "caution_and_advice": "realtime_safety_alert",
    "infrastructure_and_utility_damage": "realtime_safety_alert",
}
CAP = 1225

#HumAID (unchanged)
humaid_filtered = { "realtime_safety_alert": []}
for example in dataset["train"]:
    label = example["class_label"]
    if label in CATEGORY_MAPPING:
        humaid_filtered[CATEGORY_MAPPING[label]].append(example["tweet_text"])


realtime_safety_alert_texts = (
    random.sample(humaid_filtered["realtime_safety_alert"], CAP - SA_GENERATED)
    + safety_alert_generated
)

#BBC News:restrict to headline-length text
def truncate_to_headline(text, max_words=15):
    first_sentence = text.split(". ")[0]
    words = first_sentence.split()
    return " ".join(words[:max_words])


#information_update: register augmentation
#The BBC corpus supplies the headline register only. These templates
#add first-person, clinical/formal, and log registers.

iu_topics = [
    "the planning application", "the weather forecast", "the timetable changes",
    "the share index", "the library opening hours", "the road resurfacing schedule",
    "the recycling collection dates", "the school term dates",
    "the parking permit renewal", "the bus route review",
    "the heritage listing decision", "the allotment waiting list",
    "the flood defence consultation", "the street lighting upgrade",
    "the community grant awards", "the cycle lane proposal",
]
iu_sources = [
    "the council bulletin", "the parish notice", "the regional desk",
    "the information office", "the public register", "the weekly circular",
    "the notice board", "the published minutes",
]
iu_states = [
    "now on file", "posted this week", "open for comment",
    "listed in the register", "carried forward unchanged",
    "available on request", "noted without objection", "set for review",
]

#Register family A: first-person / conversational
iu_templates_personal = [
    lambda t, s, st: f"Did you hear {t} came through?",
    lambda t, s, st: f"Someone mentioned {t} are out.",
    lambda t, s, st: f"Have you seen that {t} is {st}?",
    lambda t, s, st: f"My colleague says {t} came in from {s}.",
]

#Register family B: clinical / formal
iu_templates_formal = [
    lambda t, s, st: f"Editorial note: {t} {st}",
    lambda t, s, st: f"{t.capitalize()} {st}, no further comment issued",
    lambda t, s, st: f"Publication confirmed: {t} {st}",
    lambda t, s, st: f"For information only — {t} {st}",
]

#Register family C: log / status
iu_templates_log = [
    lambda t, s, st: f"Logged: {t} received from {s}",
    lambda t, s, st: f"Bulletin: {t} {st}",
    lambda t, s, st: f"Report received: {t} {st}",
    lambda t, s, st: f"Status: {t} {st} via {s}",
]

#the BBC headlines already cover the headline register
iu_template_families = [
    iu_templates_personal, iu_templates_formal, iu_templates_log,
]

IU_GENERATED = 306          # 25% of the 1225-example class

info_update_generated = []
_iu_per_family = IU_GENERATED // len(iu_template_families) + 1
for _fam in iu_template_families:
    info_update_generated += generate_unique_sentences_multi(
        iu_topics, [iu_sources], iu_states, _fam, _iu_per_family, num_extra_slots=1
    )
info_update_generated = info_update_generated[:IU_GENERATED]
print(f"information_update (generated): {len(info_update_generated)} sentences")

info_update_texts = (
    [truncate_to_headline(t) for t in bbc_dataset["train"]["text"]][:CAP - IU_GENERATED]
    + info_update_generated
)

#healthcare_monitoring / routine_data:multi-template generation

with open(os.path.join(OUT, "healthcare_monitoring_examples.txt")) as f:
    healthcare_monitoring_texts = [line.strip() for line in f]

with open(os.path.join(OUT, "routine_data_examples.txt")) as f:
    routine_data_texts = [line.strip() for line in f]


#combining all data
all_texts = (
    healthcare_emergency_texts + realtime_safety_alert_texts +
    info_update_texts + healthcare_monitoring_texts + routine_data_texts
)
all_labels = (
    ["healthcare_emergency"] * len(healthcare_emergency_texts) +
    ["realtime_safety_alert"] * len(realtime_safety_alert_texts) +
    ["information_update"] * len(info_update_texts) +
    ["healthcare_monitoring"] * len(healthcare_monitoring_texts) +
    ["routine_data"] * len(routine_data_texts)
)

print(f"Total examples: {len(all_texts)}")
for cat in set(all_labels):
    print(f"  {cat}: {all_labels.count(cat)}")

# Sanity check: confirm the length mismatch is actually fixed
avg_lengths = {}
for cat in set(all_labels):
    texts_in_cat = [t for t, l in zip(all_texts, all_labels) if l == cat]
    avg_lengths[cat] = sum(len(t.split()) for t in texts_in_cat) / len(texts_in_cat)
print("\nAverage word count per category:")
for cat, avg in avg_lengths.items():
    print(f"  {cat}: {avg:.1f} words")

#4. Held-out task text (HumAID / BBC test splits, fresh templates)
import random

TASK_POOL_SEED = 77          # different from the training seed (19)

#HumAID test split
humaid_test_filtered = {"healthcare_emergency": [], "realtime_safety_alert": []}
for example in dataset["test"]:
    label = example["class_label"]
    if label in CATEGORY_MAPPING:
        humaid_test_filtered[CATEGORY_MAPPING[label]].append(example["tweet_text"])

#BBC test split, same headline truncation as training ---
info_update_pool = [truncate_to_headline(t) for t in bbc_dataset["test"]["text"]]

#Template classes: fresh sentences, different seed, training text removed
random.seed(TASK_POOL_SEED)
_train_hm = set(healthcare_monitoring_texts)
_hm_candidates = []
for _fam in hm_template_families:
    _hm_candidates += generate_unique_sentences_multi(
        hm_subjects, [hm_devices, hm_readings], hm_contexts, _fam, 400, num_extra_slots=2
    )
healthcare_monitoring_pool = [t for t in _hm_candidates if t not in _train_hm][:500]

_train_rd = set(routine_data_texts)
_rd_candidates = []
for _fam in rd_template_families:
    _rd_candidates += generate_unique_sentences_multi(
        rd_subjects, [rd_readings], rd_contexts, _fam, 400, num_extra_slots=1
    )
routine_data_pool = [t for t in _rd_candidates if t not in _train_rd][:500]
#Pools keyed by semantic class, for the task generator
task_text_pools = {
    "healthcare_emergency":  healthcare_emergency_pool,
    "realtime_safety_alert": humaid_test_filtered["realtime_safety_alert"],
    "information_update":    info_update_pool,
    "healthcare_monitoring": healthcare_monitoring_pool,
    "routine_data":          routine_data_pool,
}

print("Held-out task text pools:")
for cls, pool in task_text_pools.items():
    print(f"  {cls}: {len(pool)} texts")


#5.Save
corpus = pd.DataFrame({"text": all_texts, "label": all_labels})
corpus.to_csv(os.path.join(OUT, "corpus.csv"), index=False)

train_df, val_df = train_test_split(
    corpus, test_size=0.1, random_state=42, stratify=corpus["label"]
)
train_df.to_csv(os.path.join(OUT, "train.csv"), index=False)
val_df.to_csv(os.path.join(OUT, "val.csv"), index=False)

with open(os.path.join(OUT, "heldout_pools.json"), "w") as f:
    json.dump(task_text_pools, f, indent=1)

print(f"\ncorpus: {len(corpus)}  train: {len(train_df)}  val: {len(val_df)}")
print("written to", os.path.abspath(OUT))
