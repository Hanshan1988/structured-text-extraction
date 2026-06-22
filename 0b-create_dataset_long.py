"""
Generate structured_extraction_long_100.jsonl — 100 longer labeled extraction examples
(multi-sentence passages, 6–14 extractions each) appended as a second batch.

Same 8 subsets as batch 1, same langextract JSONL schema.
"""

import json
import uuid
from pathlib import Path


def make_extractions(text: str, pairs: list[tuple[str, str]]) -> list[dict]:
    used_spans: set[tuple[int, int]] = set()
    result = []
    for cls, frag in pairs:
        search_from = 0
        while True:
            idx = text.find(frag, search_from)
            if idx == -1:
                raise ValueError(
                    f"Fragment not found:\n  text={text!r}\n  frag={frag!r}"
                )
            span = (idx, idx + len(frag))
            if span not in used_spans:
                used_spans.add(span)
                result.append({
                    "extraction_class": cls,
                    "extraction_text": frag,
                    "char_interval": {"start_pos": idx, "end_pos": idx + len(frag)},
                    "alignment_status": "match_exact",
                })
                break
            search_from = idx + 1
    result.sort(key=lambda x: x["char_interval"]["start_pos"])
    return result


def rec(text, pairs, subset, domain, difficulty, extraction_classes):
    return {
        "text": text,
        "extractions": make_extractions(text, pairs),
        "document_id": f"doc_{uuid.uuid4().hex[:8]}",
        "metadata": {
            "subset": subset,
            "domain": domain,
            "difficulty": difficulty,
            "extraction_classes": extraction_classes,
            "source": "synthetic",
            "batch": 2,
        },
    }


records = []

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 1 — medical_medication  (15 long examples)
# ─────────────────────────────────────────────────────────────────────────────
MED = ["medication", "dosage", "route", "frequency", "duration"]

med_med = [
    (
        "Upon discharge, the patient was prescribed Lisinopril 10 mg PO once daily for hypertension, "
        "Atorvastatin 40 mg PO at bedtime for dyslipidemia, Metformin 1000 mg PO twice daily with meals "
        "for type 2 diabetes, and Aspirin 81 mg PO once daily indefinitely for cardioprotection.",
        [
            ("medication","Lisinopril"),("dosage","10 mg"),("route","PO"),("frequency","once daily"),
            ("medication","Atorvastatin"),("dosage","40 mg"),("route","PO"),("frequency","at bedtime"),
            ("medication","Metformin"),("dosage","1000 mg"),("route","PO"),("frequency","twice daily"),
            ("medication","Aspirin"),("dosage","81 mg"),("route","PO"),("frequency","once daily"),
        ],
        "hard",
    ),
    (
        "Anticoagulation consisted of Warfarin 5 mg PO daily with weekly INR monitoring for three months, "
        "bridged by Enoxaparin 1 mg/kg subcutaneously every 12 hours for the first 5 days.",
        [
            ("medication","Warfarin"),("dosage","5 mg"),("route","PO"),("frequency","daily"),
            ("duration","three months"),
            ("medication","Enoxaparin"),("dosage","1 mg/kg"),("route","subcutaneously"),
            ("frequency","every 12 hours"),("duration","first 5 days"),
        ],
        "hard",
    ),
    (
        "Post-operative pain management included Morphine 2 mg IV every 4 hours for the first 24 hours, "
        "transitioning to Oxycodone 5 mg PO every 6 hours for two days, then Acetaminophen 500 mg PO "
        "every 6 hours as needed.",
        [
            ("medication","Morphine"),("dosage","2 mg"),("route","IV"),("frequency","every 4 hours"),
            ("duration","first 24 hours"),
            ("medication","Oxycodone"),("dosage","5 mg"),("route","PO"),("frequency","every 6 hours"),
            ("duration","two days"),
            ("medication","Acetaminophen"),("dosage","500 mg"),("route","PO"),("frequency","every 6 hours"),
        ],
        "hard",
    ),
    (
        "CHOP chemotherapy consisted of Cyclophosphamide 750 mg/m² IV on day 1, Doxorubicin 50 mg/m² IV "
        "on day 1, Vincristine 1.4 mg/m² IV on day 1, and Prednisone 100 mg PO daily on days 1–5, "
        "repeated every 21 days for 6 cycles.",
        [
            ("medication","Cyclophosphamide"),("dosage","750 mg/m²"),("route","IV"),
            ("medication","Doxorubicin"),("dosage","50 mg/m²"),("route","IV"),
            ("medication","Vincristine"),("dosage","1.4 mg/m²"),("route","IV"),
            ("medication","Prednisone"),("dosage","100 mg"),("route","PO"),("frequency","daily"),
            ("duration","every 21 days for 6 cycles"),
        ],
        "hard",
    ),
    (
        "HIV treatment was initiated with a three-drug regimen: Tenofovir 300 mg PO once daily, "
        "Emtricitabine 200 mg PO once daily, and Efavirenz 600 mg PO at bedtime, all to be taken indefinitely.",
        [
            ("medication","Tenofovir"),("dosage","300 mg"),("route","PO"),("frequency","once daily"),
            ("medication","Emtricitabine"),("dosage","200 mg"),("route","PO"),("frequency","once daily"),
            ("medication","Efavirenz"),("dosage","600 mg"),("route","PO"),("frequency","at bedtime"),
        ],
        "hard",
    ),
    (
        "The child received Amoxicillin-Clavulanate 45 mg/kg/day PO divided every 12 hours for 10 days "
        "for acute otitis media, along with Ibuprofen 10 mg/kg PO every 6 hours as needed for fever, "
        "not to exceed 40 mg/kg/day.",
        [
            ("medication","Amoxicillin-Clavulanate"),("dosage","45 mg/kg/day"),("route","PO"),
            ("frequency","every 12 hours"),("duration","10 days"),
            ("medication","Ibuprofen"),("dosage","10 mg/kg"),("route","PO"),("frequency","every 6 hours"),
        ],
        "hard",
    ),
    (
        "Cardiac medications were adjusted: Carvedilol was uptitrated from 6.25 mg PO BID to 12.5 mg PO BID, "
        "Furosemide 40 mg PO daily was continued, Spironolactone 25 mg PO daily was added, "
        "and Digoxin 0.125 mg PO daily was maintained with monthly serum level checks.",
        [
            ("medication","Carvedilol"),("dosage","6.25 mg"),("route","PO"),("frequency","BID"),
            ("dosage","12.5 mg"),("route","PO"),("frequency","BID"),
            ("medication","Furosemide"),("dosage","40 mg"),("route","PO"),("frequency","daily"),
            ("medication","Spironolactone"),("dosage","25 mg"),("route","PO"),("frequency","daily"),
            ("medication","Digoxin"),("dosage","0.125 mg"),("route","PO"),("frequency","daily"),
        ],
        "hard",
    ),
    (
        "Psychiatric medications included Sertraline 100 mg PO every morning for depression, "
        "Quetiapine 50 mg PO at bedtime for augmentation, and Lorazepam 0.5 mg PO twice daily as needed "
        "for anxiety, with a plan to taper Lorazepam over four weeks.",
        [
            ("medication","Sertraline"),("dosage","100 mg"),("route","PO"),("frequency","every morning"),
            ("medication","Quetiapine"),("dosage","50 mg"),("route","PO"),("frequency","at bedtime"),
            ("medication","Lorazepam"),("dosage","0.5 mg"),("route","PO"),("frequency","twice daily"),
            ("duration","four weeks"),
        ],
        "hard",
    ),
    (
        "ICU sedation protocol prescribed Propofol 5–50 mcg/kg/min IV continuously, with Fentanyl 25 mcg IV "
        "every hour as needed for breakthrough pain, and Midazolam 2 mg IV as needed for refractory agitation.",
        [
            ("medication","Propofol"),("dosage","5–50 mcg/kg/min"),("route","IV"),("frequency","continuously"),
            ("medication","Fentanyl"),("dosage","25 mcg"),("route","IV"),("frequency","every hour"),
            ("medication","Midazolam"),("dosage","2 mg"),("route","IV"),
        ],
        "hard",
    ),
    (
        "Step-up antihypertensive therapy: Amlodipine 5 mg PO daily was increased to 10 mg PO daily, "
        "then Ramipril 5 mg PO once daily was added, followed by Hydrochlorothiazide 12.5 mg PO daily "
        "when blood pressure remained above target on dual therapy.",
        [
            ("medication","Amlodipine"),("dosage","5 mg"),("route","PO"),("frequency","daily"),
            ("dosage","10 mg"),("route","PO"),("frequency","daily"),
            ("medication","Ramipril"),("dosage","5 mg"),("route","PO"),("frequency","once daily"),
            ("medication","Hydrochlorothiazide"),("dosage","12.5 mg"),("route","PO"),("frequency","daily"),
        ],
        "hard",
    ),
    (
        "For the acute asthma exacerbation the patient received Albuterol 2.5 mg via nebulizer every 20 minutes "
        "for three doses, then Ipratropium 0.5 mg via nebulizer every 4 hours, and Methylprednisolone 125 mg IV "
        "every 6 hours for 48 hours.",
        [
            ("medication","Albuterol"),("dosage","2.5 mg"),("route","nebulizer"),
            ("frequency","every 20 minutes"),("duration","three doses"),
            ("medication","Ipratropium"),("dosage","0.5 mg"),("route","nebulizer"),
            ("frequency","every 4 hours"),
            ("medication","Methylprednisolone"),("dosage","125 mg"),("route","IV"),
            ("frequency","every 6 hours"),("duration","48 hours"),
        ],
        "hard",
    ),
    (
        "Empirical sepsis antibiotics included Piperacillin-Tazobactam 4.5 g IV every 6 hours, "
        "Vancomycin 25 mg/kg IV every 8 hours with renal dosing adjustments, and Metronidazole 500 mg IV "
        "every 8 hours for anaerobic coverage, all for a planned 14-day course.",
        [
            ("medication","Piperacillin-Tazobactam"),("dosage","4.5 g"),("route","IV"),
            ("frequency","every 6 hours"),
            ("medication","Vancomycin"),("dosage","25 mg/kg"),("route","IV"),("frequency","every 8 hours"),
            ("medication","Metronidazole"),("dosage","500 mg"),("route","IV"),("frequency","every 8 hours"),
            ("duration","14-day course"),
        ],
        "hard",
    ),
    (
        "Insulin regimen: Insulin Glargine 30 units subcutaneously at bedtime as basal coverage, "
        "Insulin Aspart 8 units subcutaneously before each meal as bolus dosing, with a sliding scale "
        "providing 2 extra units for every 50 mg/dL glucose above 200 mg/dL.",
        [
            ("medication","Insulin Glargine"),("dosage","30 units"),("route","subcutaneously"),
            ("frequency","at bedtime"),
            ("medication","Insulin Aspart"),("dosage","8 units"),("route","subcutaneously"),
            ("frequency","before each meal"),
        ],
        "hard",
    ),
    (
        "Post-transplant immunosuppression: Tacrolimus 0.1 mg/kg PO BID targeting trough levels of 8–12 ng/mL, "
        "Mycophenolate Mofetil 1 g PO BID, and Prednisone 20 mg PO daily tapering by 5 mg weekly "
        "to a maintenance dose of 5 mg PO daily.",
        [
            ("medication","Tacrolimus"),("dosage","0.1 mg/kg"),("route","PO"),("frequency","BID"),
            ("medication","Mycophenolate Mofetil"),("dosage","1 g"),("route","PO"),("frequency","BID"),
            ("medication","Prednisone"),("dosage","20 mg"),("route","PO"),("frequency","daily"),
            ("dosage","5 mg"),("route","PO"),("frequency","daily"),
        ],
        "hard",
    ),
    (
        "Anticoagulation for atrial fibrillation: Rivaroxaban 20 mg PO once daily with the evening meal, "
        "replacing previous Warfarin 7.5 mg PO daily, with Metoprolol 25 mg PO twice daily continued "
        "for rate control and Digoxin 0.25 mg PO daily added for additional rate control.",
        [
            ("medication","Rivaroxaban"),("dosage","20 mg"),("route","PO"),("frequency","once daily"),
            ("medication","Warfarin"),("dosage","7.5 mg"),("route","PO"),("frequency","daily"),
            ("medication","Metoprolol"),("dosage","25 mg"),("route","PO"),("frequency","twice daily"),
            ("medication","Digoxin"),("dosage","0.25 mg"),("route","PO"),("frequency","daily"),
        ],
        "hard",
    ),
]

for text, pairs, diff in med_med:
    records.append(rec(text, pairs, "medical_medication", "medical", diff, MED))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 2 — medical_clinical  (15 long examples)
# ─────────────────────────────────────────────────────────────────────────────
CLIN = ["symptom","diagnosis","procedure","lab_test","lab_value","anatomy","finding"]

med_clin = [
    (
        "Mr. Johnson, 68, with known coronary artery disease, presented with acute chest pain radiating "
        "to the left arm, diaphoresis, and shortness of breath. EKG showed ST elevation in leads II, III, "
        "and aVF. Troponin I peaked at 12.4 ng/mL. Emergency cardiac catheterization revealed 95% occlusion "
        "of the right coronary artery treated with percutaneous coronary intervention and a drug-eluting stent.",
        [
            ("diagnosis","coronary artery disease"),("symptom","acute chest pain"),("anatomy","left arm"),
            ("symptom","diaphoresis"),("symptom","shortness of breath"),
            ("procedure","EKG"),("finding","ST elevation"),("anatomy","leads II, III, and aVF"),
            ("lab_test","Troponin I"),("lab_value","12.4 ng/mL"),
            ("procedure","cardiac catheterization"),("finding","95% occlusion"),
            ("anatomy","right coronary artery"),("procedure","percutaneous coronary intervention"),
        ],
        "hard",
    ),
    (
        "The 45-year-old female presented with progressive fatigue, weight gain of 8 kg, cold intolerance, "
        "constipation, and dry skin over 6 months. TSH was 42.3 mIU/L and free T4 0.4 ng/dL, confirming "
        "primary hypothyroidism. Thyroid ultrasound demonstrated a heterogeneous gland with multiple nodules, "
        "the largest measuring 1.8 cm in the right lobe.",
        [
            ("symptom","progressive fatigue"),("symptom","cold intolerance"),
            ("symptom","constipation"),("symptom","dry skin"),
            ("lab_test","TSH"),("lab_value","42.3 mIU/L"),
            ("lab_test","free T4"),("lab_value","0.4 ng/dL"),
            ("diagnosis","primary hypothyroidism"),
            ("procedure","Thyroid ultrasound"),("finding","multiple nodules"),
            ("finding","1.8 cm"),("anatomy","right lobe"),
        ],
        "hard",
    ),
    (
        "The 72-year-old COPD patient presented with increased dyspnea, productive cough with purulent sputum, "
        "and wheezing. Chest X-ray showed hyperinflated lungs with flattened diaphragms and no pneumonia. "
        "ABG on room air: pH 7.32, PaCO2 58 mmHg, PaO2 58 mmHg, bicarbonate 29 mEq/L, consistent with "
        "acute-on-chronic respiratory acidosis.",
        [
            ("diagnosis","COPD"),("symptom","increased dyspnea"),("symptom","productive cough"),
            ("symptom","wheezing"),
            ("procedure","Chest X-ray"),("finding","hyperinflated lungs"),("finding","flattened diaphragms"),
            ("procedure","ABG"),("lab_test","pH"),("lab_value","7.32"),
            ("lab_test","PaCO2"),("lab_value","58 mmHg"),
            ("lab_test","PaO2"),("lab_value","58 mmHg"),
            ("lab_test","bicarbonate"),("lab_value","29 mEq/L"),
            ("diagnosis","acute-on-chronic respiratory acidosis"),
        ],
        "hard",
    ),
    (
        "The 59-year-old male arrived with sudden right-sided weakness and expressive aphasia of 2-hour "
        "duration. NIHSS score was 14. Non-contrast CT head showed no hemorrhage. CT angiography demonstrated "
        "occlusion of the left middle cerebral artery. IV tPA 0.9 mg/kg was given within the 4.5-hour window "
        "followed by mechanical thrombectomy achieving TICI 2b reperfusion.",
        [
            ("symptom","right-sided weakness"),("symptom","expressive aphasia"),
            ("procedure","NIHSS"),("lab_value","14"),
            ("procedure","Non-contrast CT head"),("finding","no hemorrhage"),
            ("procedure","CT angiography"),("finding","occlusion"),("anatomy","left middle cerebral artery"),
            ("procedure","mechanical thrombectomy"),("finding","TICI 2b reperfusion"),
        ],
        "hard",
    ),
    (
        "A 55-year-old female presented with fever of 39.8°C, altered mental status, hypotension with BP "
        "85/50 mmHg, and tachycardia at 118 bpm. WBC was 22,000/μL, procalcitonin 18.6 ng/mL, and lactate "
        "4.2 mmol/L. CT abdomen revealed perforated diverticulitis with free air and a pelvic abscess "
        "measuring 6 x 4 cm, requiring emergency sigmoid colectomy.",
        [
            ("symptom","fever"),("lab_value","39.8°C"),("symptom","altered mental status"),
            ("symptom","hypotension"),("lab_test","BP"),("lab_value","85/50 mmHg"),
            ("lab_test","WBC"),("lab_value","22,000/μL"),
            ("lab_test","procalcitonin"),("lab_value","18.6 ng/mL"),
            ("lab_test","lactate"),("lab_value","4.2 mmol/L"),
            ("procedure","CT abdomen"),("diagnosis","perforated diverticulitis"),("finding","free air"),
            ("finding","pelvic abscess"),("finding","6 x 4 cm"),("procedure","sigmoid colectomy"),
        ],
        "hard",
    ),
    (
        "Admission labs: BUN 78 mg/dL and creatinine 6.8 mg/dL versus baseline creatinine 1.1 mg/dL. "
        "Urinalysis showed 3+ protein, muddy brown casts, and fractional excretion of sodium 2.8%, "
        "consistent with acute tubular necrosis. Renal biopsy confirmed extensive tubular epithelial necrosis "
        "with interstitial edema, confirming acute kidney injury stage 3.",
        [
            ("lab_test","BUN"),("lab_value","78 mg/dL"),
            ("lab_test","creatinine"),("lab_value","6.8 mg/dL"),
            ("lab_test","fractional excretion of sodium"),("lab_value","2.8%"),
            ("diagnosis","acute tubular necrosis"),
            ("procedure","Renal biopsy"),("finding","tubular epithelial necrosis"),
            ("finding","interstitial edema"),("diagnosis","acute kidney injury stage 3"),
        ],
        "hard",
    ),
    (
        "The 38-year-old female presented with symmetric polyarthritis of bilateral wrists, MCPs, and PIPs, "
        "morning stiffness lasting 3 hours, and weight loss of 4 kg over 3 months. Rheumatoid factor was "
        "256 IU/mL, anti-CCP 180 units/mL, CRP 48 mg/L, and ESR 78 mm/hr. Hand X-rays showed periarticular "
        "osteopenia and marginal erosions at the 2nd and 3rd MCPs bilaterally, confirming rheumatoid arthritis.",
        [
            ("symptom","polyarthritis"),("anatomy","bilateral wrists"),("anatomy","MCPs"),("anatomy","PIPs"),
            ("symptom","morning stiffness"),
            ("lab_test","Rheumatoid factor"),("lab_value","256 IU/mL"),
            ("lab_test","anti-CCP"),("lab_value","180 units/mL"),
            ("lab_test","CRP"),("lab_value","48 mg/L"),
            ("lab_test","ESR"),("lab_value","78 mm/hr"),
            ("procedure","Hand X-rays"),("finding","periarticular osteopenia"),
            ("finding","marginal erosions"),("diagnosis","rheumatoid arthritis"),
        ],
        "hard",
    ),
    (
        "The patient presented with hematemesis and melena with hemoglobin dropping from 13.2 to 7.8 g/dL "
        "over 24 hours. Upper endoscopy revealed a 1.5 cm posterior duodenal ulcer with a visible vessel "
        "(Forrest Ia), treated with epinephrine injection and hemostatic clip placement. H. pylori testing "
        "was positive by rapid urease test.",
        [
            ("symptom","hematemesis"),("symptom","melena"),
            ("lab_test","hemoglobin"),("lab_value","13.2"),("lab_value","7.8 g/dL"),
            ("procedure","Upper endoscopy"),
            ("finding","1.5 cm posterior duodenal ulcer"),("anatomy","duodenal"),
            ("procedure","epinephrine injection"),("procedure","hemostatic clip placement"),
            ("finding","H. pylori"),("procedure","rapid urease test"),
        ],
        "hard",
    ),
    (
        "The 42-year-old female presented with acute pleuritic chest pain, tachycardia at 112 bpm, and "
        "oxygen saturation of 92% on room air. D-dimer was elevated at 4.8 μg/mL. CT pulmonary angiography "
        "demonstrated bilateral pulmonary emboli involving the right main pulmonary artery and left lower lobe "
        "segmental arteries, with S1Q3T3 pattern and new right bundle branch block on EKG.",
        [
            ("symptom","pleuritic chest pain"),("lab_test","tachycardia"),("lab_value","112 bpm"),
            ("lab_test","oxygen saturation"),("lab_value","92%"),
            ("lab_test","D-dimer"),("lab_value","4.8 μg/mL"),
            ("procedure","CT pulmonary angiography"),("diagnosis","bilateral pulmonary emboli"),
            ("anatomy","right main pulmonary artery"),("anatomy","left lower lobe"),
            ("finding","S1Q3T3 pattern"),("finding","right bundle branch block"),
            ("procedure","EKG"),
        ],
        "hard",
    ),
    (
        "The 51-year-old with alcoholic cirrhosis underwent therapeutic paracentesis removing 6 liters. "
        "Ascitic fluid PMN count was 320 cells/μL confirming spontaneous bacterial peritonitis. "
        "Labs showed total bilirubin 8.4 mg/dL, INR 2.1, albumin 2.2 g/dL; MELD score was 24. "
        "Grade 2 hepatic encephalopathy with asterixis and confusion was also documented.",
        [
            ("diagnosis","alcoholic cirrhosis"),("procedure","therapeutic paracentesis"),
            ("lab_test","Ascitic fluid PMN count"),("lab_value","320 cells/μL"),
            ("diagnosis","spontaneous bacterial peritonitis"),
            ("lab_test","total bilirubin"),("lab_value","8.4 mg/dL"),
            ("lab_test","INR"),("lab_value","2.1"),
            ("lab_test","albumin"),("lab_value","2.2 g/dL"),
            ("lab_test","MELD score"),("lab_value","24"),
            ("diagnosis","hepatic encephalopathy"),("finding","asterixis"),
        ],
        "hard",
    ),
    (
        "A 63-year-old male was diagnosed with non-small cell lung cancer, adenocarcinoma, stage IIIB "
        "(cT3N2M0) via CT-guided biopsy of a right hilar mass measuring 4.2 x 3.8 cm. Molecular testing "
        "revealed EGFR exon 19 deletion. PET scan showed FDG-avid mediastinal lymphadenopathy and no "
        "distant metastases. He was referred for concurrent chemoradiation with Carboplatin and Paclitaxel.",
        [
            ("diagnosis","non-small cell lung cancer"),("diagnosis","adenocarcinoma"),
            ("procedure","CT-guided biopsy"),("anatomy","right hilar"),("finding","4.2 x 3.8 cm"),
            ("finding","EGFR exon 19 deletion"),
            ("procedure","PET scan"),("finding","mediastinal lymphadenopathy"),
            ("medication","Carboplatin"),("medication","Paclitaxel"),
        ],
        "hard",
    ),
    (
        "A 28-year-old female presented with polydipsia, polyuria of approximately 8 liters per day, "
        "and nocturia 5–6 times per night. Serum sodium was 148 mEq/L, serum osmolality 305 mOsm/kg, "
        "and urine osmolality 180 mOsm/kg, consistent with central diabetes insipidus. MRI pituitary "
        "showed a 6 mm lesion with loss of the T1 bright spot in the posterior pituitary.",
        [
            ("symptom","polydipsia"),("symptom","polyuria"),("symptom","nocturia"),
            ("lab_test","Serum sodium"),("lab_value","148 mEq/L"),
            ("lab_test","serum osmolality"),("lab_value","305 mOsm/kg"),
            ("lab_test","urine osmolality"),("lab_value","180 mOsm/kg"),
            ("diagnosis","central diabetes insipidus"),
            ("procedure","MRI pituitary"),("finding","6 mm lesion"),("anatomy","posterior pituitary"),
        ],
        "hard",
    ),
    (
        "The 67-year-old female had a 2-year history of resting tremor, bradykinesia, and rigidity "
        "predominantly affecting the right upper extremity. MMSE scored 27/30. DaTscan showed reduced "
        "dopamine transporter uptake in the bilateral caudate and putamen, more pronounced on the left side. "
        "A clinical diagnosis of idiopathic Parkinson's disease was established using UK Brain Bank criteria.",
        [
            ("symptom","resting tremor"),("symptom","bradykinesia"),("symptom","rigidity"),
            ("anatomy","right upper extremity"),
            ("procedure","MMSE"),("lab_value","27/30"),
            ("procedure","DaTscan"),("finding","reduced dopamine transporter uptake"),
            ("anatomy","bilateral caudate and putamen"),
            ("diagnosis","idiopathic Parkinson's disease"),
        ],
        "hard",
    ),
    (
        "The 35-year-old male presented with fatigue, pallor, jaundice, and splenomegaly extending 5 cm "
        "below the left costal margin. CBC showed hemoglobin 6.8 g/dL, MCV 112 fL, and reticulocyte count "
        "18%. Peripheral blood smear demonstrated macrocytosis and hypersegmented neutrophils. Vitamin B12 "
        "was less than 50 pg/mL and folate 1.8 ng/mL, confirming megaloblastic anemia.",
        [
            ("symptom","fatigue"),("symptom","pallor"),("symptom","jaundice"),
            ("finding","splenomegaly"),("finding","5 cm"),("anatomy","left costal margin"),
            ("lab_test","hemoglobin"),("lab_value","6.8 g/dL"),
            ("lab_test","MCV"),("lab_value","112 fL"),
            ("lab_test","reticulocyte count"),("lab_value","18%"),
            ("procedure","Peripheral blood smear"),("finding","macrocytosis"),
            ("lab_test","Vitamin B12"),("lab_value","less than 50 pg/mL"),
            ("lab_test","folate"),("lab_value","1.8 ng/mL"),
            ("diagnosis","megaloblastic anemia"),
        ],
        "hard",
    ),
    (
        "The 28-year-old male sustained a high-speed motor vehicle accident with severe right thigh pain "
        "and inability to bear weight. X-ray of the right femur revealed a comminuted midshaft fracture "
        "with 3 cm shortening. CT confirmed no femoral artery injury and no pelvic fractures. He underwent "
        "intramedullary nail fixation within 6 hours under general anesthesia with estimated blood loss 350 mL.",
        [
            ("symptom","severe right thigh pain"),("anatomy","right femur"),
            ("procedure","X-ray"),("diagnosis","comminuted midshaft fracture"),("finding","3 cm shortening"),
            ("procedure","CT"),
            ("procedure","intramedullary nail fixation"),("lab_value","350 mL"),
        ],
        "hard",
    ),
]

for text, pairs, diff in med_clin:
    records.append(rec(text, pairs, "medical_clinical", "medical", diff, CLIN))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 3 — legal  (15 long examples)
# ─────────────────────────────────────────────────────────────────────────────
LEGAL = ["party","date","obligation","condition","jurisdiction","penalty","term"]

legal = [
    (
        "This Software License Agreement (the 'Agreement') is entered into as of March 15, 2024, by and "
        "between DataTech Inc., a Delaware corporation ('Licensor'), and Omega Solutions LLC, a Texas "
        "limited liability company ('Licensee'). The Licensee shall pay an annual license fee of $120,000 "
        "due on the first business day of each calendar year for the Initial Term of three years.",
        [
            ("date","March 15, 2024"),("party","DataTech Inc."),("party","Omega Solutions LLC"),
            ("party","Licensor"),("party","Licensee"),
            ("obligation","pay an annual license fee"),("penalty","$120,000"),
            ("term","three years"),
        ],
        "hard",
    ),
    (
        "The Contractor agrees to complete all deliverables by June 30, 2024, and to provide weekly progress "
        "reports to the Client every Friday. In the event of a delay exceeding ten (10) business days, "
        "the Contractor shall pay liquidated damages of $5,000 per day to the Client, up to a maximum "
        "of $100,000.",
        [
            ("party","Contractor"),("obligation","complete all deliverables"),("date","June 30, 2024"),
            ("obligation","provide weekly progress reports"),("party","Client"),
            ("condition","delay exceeding ten (10) business days"),
            ("penalty","$5,000 per day"),("penalty","$100,000"),
        ],
        "hard",
    ),
    (
        "This Non-Disclosure Agreement shall be governed by the laws of the State of California. "
        "The Receiving Party agrees to keep Confidential Information secret for a period of five (5) years "
        "from the Effective Date of January 1, 2024, and shall not disclose such information to any third "
        "party without prior written consent from the Disclosing Party.",
        [
            ("jurisdiction","State of California"),("party","Receiving Party"),
            ("obligation","keep Confidential Information secret"),("term","five (5) years"),
            ("date","January 1, 2024"),("party","Disclosing Party"),
        ],
        "medium",
    ),
    (
        "Either party may terminate this Agreement for convenience upon ninety (90) days written notice. "
        "Upon termination, the Licensee shall immediately cease using all Licensed Software and destroy "
        "all copies within thirty (30) days of termination, providing written certification of destruction "
        "to the Licensor within five (5) business days thereafter.",
        [
            ("condition","terminate this Agreement"),("term","ninety (90) days"),
            ("party","Licensee"),("obligation","cease using all Licensed Software"),
            ("term","thirty (30) days"),("party","Licensor"),
            ("term","five (5) business days"),
        ],
        "medium",
    ),
    (
        "In the Superior Court of the State of New York, County of Manhattan, Case No. 2024-CV-08821, "
        "Plaintiff GlobalMed Corp. brings this action against Defendant PharmaRx Ltd. for breach of "
        "contract and seeks damages of $8.5 million plus attorney's fees and costs.",
        [
            ("jurisdiction","Superior Court of the State of New York"),
            ("jurisdiction","County of Manhattan"),
            ("party","GlobalMed Corp."),("party","PharmaRx Ltd."),
            ("condition","breach of contract"),("penalty","$8.5 million"),
        ],
        "medium",
    ),
    (
        "The Employee agrees to a non-compete covenant restricting engagement in competing business "
        "activities within a 75-mile radius of Chicago, Illinois for twenty-four (24) months following "
        "termination of employment. Violation of this covenant shall result in injunctive relief and "
        "liquidated damages of $250,000.",
        [
            ("party","Employee"),("obligation","non-compete covenant"),
            ("condition","75-mile radius of Chicago, Illinois"),
            ("term","twenty-four (24) months"),("condition","termination of employment"),
            ("penalty","injunctive relief"),("penalty","$250,000"),
        ],
        "hard",
    ),
    (
        "The Seller represents and warrants that the Property located at 450 Park Avenue, New York, NY "
        "shall be delivered free and clear of all liens and encumbrances by the Closing Date of "
        "September 1, 2024. In the event of a title defect, the Buyer may terminate within fifteen (15) "
        "days and receive a full refund of the $2,000,000 earnest money deposit.",
        [
            ("party","Seller"),("condition","free and clear of all liens and encumbrances"),
            ("date","September 1, 2024"),("party","Buyer"),
            ("term","fifteen (15) days"),("penalty","$2,000,000 earnest money deposit"),
        ],
        "hard",
    ),
    (
        "The parties hereby agree to submit all disputes arising under this Agreement to binding arbitration "
        "administered by the American Arbitration Association in Boston, Massachusetts, under its Commercial "
        "Arbitration Rules. The arbitration award shall be final and binding and may be entered as a judgment "
        "in any court of competent jurisdiction.",
        [
            ("obligation","submit all disputes arising under this Agreement to binding arbitration"),
            ("jurisdiction","Boston, Massachusetts"),
            ("jurisdiction","court of competent jurisdiction"),
        ],
        "medium",
    ),
    (
        "Tenant shall pay a monthly base rent of $18,500 on or before the first (1st) day of each month "
        "commencing on February 1, 2024 through January 31, 2027. Late payment after a five (5) day "
        "grace period shall incur a penalty of 5% of the monthly rent plus daily interest at 1.5% per month.",
        [
            ("party","Tenant"),("obligation","pay a monthly base rent"),("penalty","$18,500"),
            ("date","February 1, 2024"),("date","January 31, 2027"),
            ("term","five (5) day grace period"),("penalty","5% of the monthly rent"),
            ("penalty","1.5% per month"),
        ],
        "hard",
    ),
    (
        "The Borrower covenants to maintain a Debt Service Coverage Ratio of at least 1.25x throughout "
        "the loan term ending December 31, 2028. Failure to maintain this ratio shall constitute an Event "
        "of Default, entitling the Lender to accelerate the outstanding principal balance of $15,000,000 "
        "and all accrued interest immediately.",
        [
            ("party","Borrower"),("obligation","maintain a Debt Service Coverage Ratio of at least 1.25x"),
            ("date","December 31, 2028"),("condition","Event of Default"),
            ("party","Lender"),("penalty","$15,000,000"),
        ],
        "hard",
    ),
    (
        "Pursuant to the Asset Purchase Agreement dated July 10, 2023, between Acquirer BrightPath Capital "
        "and Target Company NovaTech Systems Inc., the purchase price of $47 million shall be paid as "
        "follows: $35 million at closing and $12 million in earn-out payments over 24 months contingent "
        "on EBITDA targets.",
        [
            ("date","July 10, 2023"),("party","BrightPath Capital"),("party","NovaTech Systems Inc."),
            ("penalty","$47 million"),("penalty","$35 million"),("penalty","$12 million"),
            ("term","24 months"),
        ],
        "hard",
    ),
    (
        "The Franchisor grants to Franchisee an exclusive territory comprising the counties of Travis, "
        "Williamson, and Hays in the State of Texas for an Initial Franchise Term of ten (10) years "
        "commencing April 1, 2024. The Franchisee shall pay an initial franchise fee of $45,000 and "
        "ongoing royalties of 6% of gross revenues monthly.",
        [
            ("party","Franchisor"),("party","Franchisee"),
            ("jurisdiction","State of Texas"),("term","ten (10) years"),
            ("date","April 1, 2024"),("penalty","$45,000"),("penalty","6% of gross revenues"),
        ],
        "hard",
    ),
    (
        "This Indemnification Agreement requires the Indemnitor to defend, indemnify, and hold harmless "
        "the Indemnitee from all claims, losses, and liabilities arising from the Indemnitor's negligence "
        "or willful misconduct, including reasonable attorney's fees, capped at $5,000,000 per occurrence "
        "and $10,000,000 in the aggregate per calendar year.",
        [
            ("party","Indemnitor"),("obligation","defend, indemnify, and hold harmless"),
            ("party","Indemnitee"),("penalty","$5,000,000 per occurrence"),
            ("penalty","$10,000,000 in the aggregate per calendar year"),
        ],
        "hard",
    ),
    (
        "In the matter of Estate of Eleanor Hart, the Probate Court of Cook County, Illinois appointed "
        "James Hart as executor on October 15, 2023. The executor must file a full accounting within "
        "twelve (12) months and distribute assets to beneficiaries by no later than December 31, 2024, "
        "subject to a 6-month extension upon court approval.",
        [
            ("jurisdiction","Probate Court of Cook County, Illinois"),
            ("party","James Hart"),("date","October 15, 2023"),
            ("obligation","file a full accounting"),("term","twelve (12) months"),
            ("date","December 31, 2024"),("term","6-month extension"),
        ],
        "hard",
    ),
    (
        "The Supply Agreement obligates the Supplier to deliver 10,000 units of Product XR-7 to the "
        "Purchaser at a price of $24.50 per unit FOB Chicago warehouse by the 15th of each calendar month "
        "for a term of two (2) years beginning January 1, 2024. Failure to deliver on time shall result "
        "in a penalty of $500 per day per unit shortfall.",
        [
            ("party","Supplier"),("obligation","deliver 10,000 units"),
            ("party","Purchaser"),("penalty","$24.50 per unit"),
            ("term","two (2) years"),("date","January 1, 2024"),
            ("penalty","$500 per day per unit shortfall"),
        ],
        "hard",
    ),
]

for text, pairs, diff in legal:
    records.append(rec(text, pairs, "legal", "legal", diff, LEGAL))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 4 — financial  (15 long examples)
# ─────────────────────────────────────────────────────────────────────────────
FIN = ["organization","amount","date","instrument","event","percentage","person"]

financial = [
    (
        "Alphabet Inc. reported Q1 2024 results with total revenues of $80.5 billion, up 15% year-over-year, "
        "driven by Google Search revenues of $46.2 billion and Google Cloud revenues of $9.6 billion, which "
        "grew 28% year-over-year. Net income was $23.7 billion and earnings per share of $1.89 beat "
        "Wall Street estimates of $1.51 per share.",
        [
            ("organization","Alphabet Inc."),("date","Q1 2024"),("amount","$80.5 billion"),("percentage","15%"),
            ("organization","Google Search"),("amount","$46.2 billion"),
            ("organization","Google Cloud"),("amount","$9.6 billion"),("percentage","28%"),
            ("amount","$23.7 billion"),("amount","$1.89"),("amount","$1.51 per share"),
        ],
        "hard",
    ),
    (
        "The Federal Reserve voted unanimously on May 1, 2024, to keep the federal funds rate unchanged "
        "at a target range of 5.25%–5.50%, marking the sixth consecutive pause since the last rate hike "
        "in July 2023. Fed Chair Jerome Powell stated that inflation at 3.5% remains above the 2% target "
        "and that rate cuts are unlikely before September 2024.",
        [
            ("organization","Federal Reserve"),("date","May 1, 2024"),
            ("event","keep the federal funds rate unchanged"),
            ("instrument","federal funds rate"),
            ("date","July 2023"),
            ("person","Jerome Powell"),("percentage","3.5%"),("percentage","2%"),
            ("date","September 2024"),
        ],
        "hard",
    ),
    (
        "ExxonMobil completed its $59.5 billion all-stock acquisition of Pioneer Natural Resources on "
        "May 3, 2024, creating a combined entity with Permian Basin production of over 1.3 million barrels "
        "of oil equivalent per day and proved reserves of 16 billion barrels of oil equivalent.",
        [
            ("organization","ExxonMobil"),("amount","$59.5 billion"),("event","acquisition"),
            ("organization","Pioneer Natural Resources"),("date","May 3, 2024"),
            ("amount","1.3 million barrels"),("amount","16 billion barrels"),
        ],
        "medium",
    ),
    (
        "Nvidia reported fiscal Q4 2024 revenue of $22.1 billion, a 265% increase year-over-year, "
        "beating analyst consensus of $20.4 billion. Data Center revenue alone was $18.4 billion. "
        "CEO Jensen Huang announced a 10-for-1 stock split effective June 10, 2024, and a quarterly "
        "dividend increase from $0.04 to $0.10 per share.",
        [
            ("organization","Nvidia"),("date","fiscal Q4 2024"),("amount","$22.1 billion"),
            ("percentage","265%"),("amount","$20.4 billion"),("amount","$18.4 billion"),
            ("role","CEO"),("person","Jensen Huang"),("event","stock split"),("date","June 10, 2024"),
            ("amount","$0.04"),("amount","$0.10 per share"),
        ],
        "hard",
    ),
    (
        "JPMorgan Chase issued $6 billion in senior unsecured notes on April 22, 2024, in a three-tranche "
        "offering: $2 billion of 5-year notes at a yield of 5.10%, $2 billion of 10-year notes at 5.40%, "
        "and $2 billion of 30-year notes at 5.75%. Proceeds will be used for general corporate purposes.",
        [
            ("organization","JPMorgan Chase"),("amount","$6 billion"),("instrument","senior unsecured notes"),
            ("date","April 22, 2024"),
            ("amount","$2 billion"),("instrument","5-year notes"),("percentage","5.10%"),
            ("amount","$2 billion"),("instrument","10-year notes"),("percentage","5.40%"),
            ("amount","$2 billion"),("instrument","30-year notes"),("percentage","5.75%"),
        ],
        "hard",
    ),
    (
        "Warren Buffett's Berkshire Hathaway revealed in its 13F filing for Q4 2023 that it had purchased "
        "26.6 million shares of Occidental Petroleum worth approximately $1.5 billion, increasing its stake "
        "to 28.2% of the company. The filing also disclosed a new $863 million position in Chevron.",
        [
            ("person","Warren Buffett"),("organization","Berkshire Hathaway"),
            ("amount","26.6 million shares"),("organization","Occidental Petroleum"),
            ("amount","$1.5 billion"),("percentage","28.2%"),("amount","$863 million"),
            ("organization","Chevron"),
        ],
        "hard",
    ),
    (
        "The 10-year U.S. Treasury yield climbed to 4.71% on April 25, 2024, its highest level since "
        "November 2023, as stronger-than-expected GDP growth of 1.6% in Q1 2024 and core PCE inflation "
        "of 3.7% reduced expectations for Federal Reserve rate cuts.",
        [
            ("instrument","10-year U.S. Treasury"),("percentage","4.71%"),("date","April 25, 2024"),
            ("date","November 2023"),("percentage","1.6%"),("date","Q1 2024"),
            ("percentage","3.7%"),("organization","Federal Reserve"),
        ],
        "hard",
    ),
    (
        "Meta Platforms reported Q1 2024 revenue of $36.5 billion, up 27% from $28.6 billion in Q1 2023, "
        "with net income of $12.4 billion and operating margin expanding to 38%. Daily Active People across "
        "its family of apps reached 3.24 billion, a 7% year-over-year increase. CEO Mark Zuckerberg "
        "announced plans to invest $35–$40 billion in AI infrastructure in 2024.",
        [
            ("organization","Meta Platforms"),("date","Q1 2024"),("amount","$36.5 billion"),("percentage","27%"),
            ("amount","$28.6 billion"),("amount","$12.4 billion"),("percentage","38%"),
            ("percentage","7%"),("person","Mark Zuckerberg"),("amount","$35–$40 billion"),
        ],
        "hard",
    ),
    (
        "Saudi Aramco raised $6 billion through a secondary share offering in early June 2024, selling "
        "1.545 billion shares at SAR 27.25 per share ($7.28), representing a 0.64% stake in the company. "
        "The offering was oversubscribed 5.7 times. The Kingdom of Saudi Arabia remains the majority "
        "shareholder with a 98.5% stake.",
        [
            ("organization","Saudi Aramco"),("amount","$6 billion"),("event","secondary share offering"),
            ("date","June 2024"),("amount","1.545 billion shares"),("amount","SAR 27.25 per share"),
            ("percentage","0.64%"),("percentage","5.7 times"),
            ("organization","Kingdom of Saudi Arabia"),("percentage","98.5%"),
        ],
        "hard",
    ),
    (
        "Microsoft's fiscal Q3 2024 results showed total revenue of $61.9 billion, up 17% year-over-year, "
        "with cloud revenue from Azure growing 31% to $35.1 billion. Net income rose 20% to $21.9 billion. "
        "The company raised its quarterly dividend by 10% to $0.75 per share payable September 12, 2024.",
        [
            ("organization","Microsoft"),("amount","$61.9 billion"),("percentage","17%"),
            ("organization","Azure"),("percentage","31%"),("amount","$35.1 billion"),
            ("percentage","20%"),("amount","$21.9 billion"),
            ("percentage","10%"),("amount","$0.75 per share"),("date","September 12, 2024"),
        ],
        "hard",
    ),
    (
        "Blackstone completed the acquisition of Tricon Residential, a Canadian rental housing company, "
        "for approximately $3.5 billion, or $11.25 per share, on April 9, 2024. The deal was financed "
        "with $2.1 billion in equity from Blackstone Real Estate Income Trust and $1.4 billion in debt.",
        [
            ("organization","Blackstone"),("event","acquisition"),("organization","Tricon Residential"),
            ("amount","$3.5 billion"),("amount","$11.25 per share"),("date","April 9, 2024"),
            ("amount","$2.1 billion"),("organization","Blackstone Real Estate Income Trust"),
            ("amount","$1.4 billion"),
        ],
        "hard",
    ),
    (
        "The S&P 500 fell 1.57% on April 19, 2024, closing at 4,967.23 as geopolitical tensions in the "
        "Middle East escalated. The Nasdaq Composite dropped 2.05% to 15,282.01. The CBOE Volatility Index "
        "surged 16% to 21.36, its highest reading since October 2023.",
        [
            ("instrument","S&P 500"),("percentage","1.57%"),("date","April 19, 2024"),
            ("amount","4,967.23"),
            ("instrument","Nasdaq Composite"),("percentage","2.05%"),("amount","15,282.01"),
            ("instrument","CBOE Volatility Index"),("percentage","16%"),("amount","21.36"),
            ("date","October 2023"),
        ],
        "hard",
    ),
    (
        "Apollo Global Management agreed to acquire Barnes & Noble Education for $0.57 per share, or "
        "approximately $520 million, on March 20, 2024. The bid represents a 28% premium to BNED's "
        "30-day volume-weighted average price of $0.45. The transaction is expected to close in Q3 2024.",
        [
            ("organization","Apollo Global Management"),("event","acquire"),
            ("organization","Barnes & Noble Education"),("amount","$0.57 per share"),
            ("amount","$520 million"),("date","March 20, 2024"),("percentage","28%"),
            ("amount","$0.45"),("date","Q3 2024"),
        ],
        "hard",
    ),
    (
        "Amazon Web Services and Anthropic expanded their strategic partnership on March 27, 2024, with "
        "AWS committing to invest up to $4 billion in Anthropic, in addition to the $1.25 billion already "
        "invested. Anthropic will use AWS as its primary cloud provider, training its Claude models on "
        "AWS Trainium and Inferentia chips.",
        [
            ("organization","Amazon Web Services"),("organization","Anthropic"),
            ("event","expanded their strategic partnership"),("date","March 27, 2024"),
            ("amount","$4 billion"),("amount","$1.25 billion"),
        ],
        "medium",
    ),
    (
        "Palo Alto Networks reported fiscal Q3 2024 revenue of $1.98 billion, up 15% year-over-year, "
        "with next-generation security ARR growing 47% to $3.82 billion. Operating cash flow was $447.7 "
        "million. The company raised its fiscal year 2024 revenue guidance to $7.95–$8.00 billion and "
        "adjusted EPS guidance to $5.45–$5.55.",
        [
            ("organization","Palo Alto Networks"),("amount","$1.98 billion"),("percentage","15%"),
            ("percentage","47%"),("amount","$3.82 billion"),("amount","$447.7 million"),
            ("amount","$7.95–$8.00 billion"),("amount","$5.45–$5.55"),
        ],
        "hard",
    ),
]

for text, pairs, diff in financial:
    records.append(rec(text, pairs, "financial", "finance", diff, FIN))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 5 — scientific  (10 long examples)
# ─────────────────────────────────────────────────────────────────────────────
SCI = ["compound","measurement","method","organism","property","reaction"]

scientific = [
    (
        "The synthesis of graphene oxide was performed by treating natural graphite (99.9% purity) with "
        "a mixture of concentrated H2SO4 and KMnO4 at 35°C for 4 hours following the modified Hummers "
        "method. The resulting product was washed three times with deionized water and dried at 60°C for "
        "24 hours, yielding a brown powder with a C/O ratio of 2.3 by XPS analysis.",
        [
            ("compound","graphene oxide"),("compound","graphite"),
            ("compound","H2SO4"),("compound","KMnO4"),("measurement","35°C"),
            ("method","modified Hummers method"),
            ("compound","deionized water"),("measurement","60°C"),
            ("property","C/O ratio"),("measurement","2.3"),("method","XPS"),
        ],
        "hard",
    ),
    (
        "Bacillus subtilis strain 168 was cultivated in LB medium at 37°C and 200 rpm to OD600 of 0.8, "
        "then induced with 1 mM IPTG for 4 hours. Cells were lysed by sonication at 40% amplitude with "
        "15-second on/off pulses for 10 minutes on ice. The target protein was purified by Ni-NTA affinity "
        "chromatography yielding 8.4 mg/L with >95% purity assessed by SDS-PAGE.",
        [
            ("organism","Bacillus subtilis strain 168"),("method","LB medium"),
            ("measurement","37°C"),("measurement","200 rpm"),("property","OD600"),("measurement","0.8"),
            ("compound","IPTG"),("measurement","1 mM"),
            ("method","sonication"),("measurement","40% amplitude"),
            ("method","Ni-NTA affinity chromatography"),("measurement","8.4 mg/L"),
            ("measurement",">95%"),("method","SDS-PAGE"),
        ],
        "hard",
    ),
    (
        "Nanoparticle synthesis was conducted by reducing HAuCl4 (1 mM) with sodium citrate (10 mM) at "
        "95°C for 20 minutes under continuous stirring, yielding gold nanoparticles with a mean diameter "
        "of 15 ± 2 nm as measured by TEM and hydrodynamic diameter of 22 nm by DLS, with a zeta potential "
        "of −38 mV indicating good colloidal stability.",
        [
            ("compound","HAuCl4"),("measurement","1 mM"),("compound","sodium citrate"),("measurement","10 mM"),
            ("measurement","95°C"),
            ("compound","gold nanoparticles"),("measurement","15 ± 2 nm"),("method","TEM"),
            ("measurement","22 nm"),("method","DLS"),
            ("property","zeta potential"),("measurement","−38 mV"),
        ],
        "hard",
    ),
    (
        "CRISPR-Cas9 editing of the TP53 gene in HCT116 colorectal cancer cells was performed using a "
        "guide RNA with 98% on-target efficiency confirmed by T7E1 assay. Knockout clones were validated "
        "by Sanger sequencing showing 100% frameshift mutations. Western blot confirmed complete absence "
        "of p53 protein expression at 72 hours post-transfection.",
        [
            ("method","CRISPR-Cas9"),("compound","TP53 gene"),("organism","HCT116 colorectal cancer cells"),
            ("measurement","98%"),("method","T7E1 assay"),
            ("method","Sanger sequencing"),("measurement","100%"),
            ("method","Western blot"),("compound","p53 protein"),("measurement","72 hours"),
        ],
        "hard",
    ),
    (
        "The catalytic activity of palladium nanoparticles supported on Al2O3 was tested for the "
        "hydrogenation of nitrobenzene to aniline at 100°C under 10 bar H2 pressure for 3 hours. "
        "Conversion reached 99.5% with 97.8% selectivity to aniline as determined by GC-MS analysis. "
        "TOF was calculated at 1,250 h⁻¹.",
        [
            ("compound","palladium nanoparticles"),("compound","Al2O3"),
            ("reaction","hydrogenation"),("compound","nitrobenzene"),("compound","aniline"),
            ("measurement","100°C"),("measurement","10 bar"),("compound","H2"),
            ("measurement","99.5%"),("measurement","97.8%"),("method","GC-MS"),
            ("property","TOF"),("measurement","1,250 h⁻¹"),
        ],
        "hard",
    ),
    (
        "Atmospheric methane concentrations were measured at the Mauna Loa Observatory using cavity ring-down "
        "spectroscopy. Annual mean CH4 in 2023 reached 1,922.6 ppb, an increase of 11.2 ppb over 2022. "
        "The radiative forcing contribution of CH4 was estimated at 0.51 W/m² relative to 1750 pre-industrial "
        "baseline levels of approximately 722 ppb.",
        [
            ("method","cavity ring-down spectroscopy"),
            ("compound","CH4"),("measurement","1,922.6 ppb"),
            ("measurement","11.2 ppb"),
            ("property","radiative forcing"),("measurement","0.51 W/m²"),
            ("measurement","722 ppb"),
        ],
        "hard",
    ),
    (
        "Thermal stability of the polymer was evaluated by thermogravimetric analysis (TGA) under nitrogen "
        "atmosphere at a heating rate of 10°C/min from 25°C to 800°C. The onset decomposition temperature "
        "T5% was 342°C and T50% was 481°C. DSC analysis revealed a glass transition at 178°C and a "
        "melting endotherm at 263°C with enthalpy of fusion of 45.2 J/g.",
        [
            ("method","thermogravimetric analysis"),("method","TGA"),
            ("measurement","10°C/min"),("measurement","25°C"),("measurement","800°C"),
            ("property","onset decomposition temperature"),("measurement","342°C"),("measurement","481°C"),
            ("method","DSC"),("property","glass transition"),("measurement","178°C"),
            ("measurement","263°C"),("measurement","45.2 J/g"),
        ],
        "hard",
    ),
    (
        "The antibacterial activity of the synthesized compound 5c was evaluated against Staphylococcus "
        "aureus ATCC 25923 and Escherichia coli ATCC 25922 by the broth microdilution method. MIC values "
        "were 0.5 μg/mL and 1.0 μg/mL respectively. Cytotoxicity assay on HeLa cells using MTT method "
        "showed IC50 of 48.6 μg/mL, indicating a therapeutic index of 97.2.",
        [
            ("compound","compound 5c"),("organism","Staphylococcus aureus"),
            ("organism","Escherichia coli"),("method","broth microdilution"),
            ("property","MIC"),("measurement","0.5 μg/mL"),("measurement","1.0 μg/mL"),
            ("organism","HeLa cells"),("method","MTT"),
            ("property","IC50"),("measurement","48.6 μg/mL"),
        ],
        "hard",
    ),
    (
        "Flow cytometry analysis of CD4+ T cell populations in HIV-infected patients showed that treatment "
        "with Bictegravir/Emtricitabine/Tenofovir Alafenamide for 48 weeks increased mean CD4 count from "
        "312 cells/μL to 598 cells/μL. Viral load suppression below 50 copies/mL was achieved in 94% "
        "of participants as measured by quantitative RT-PCR.",
        [
            ("method","Flow cytometry"),("compound","CD4"),("compound","Bictegravir/Emtricitabine/Tenofovir Alafenamide"),
            ("measurement","48 weeks"),("measurement","312 cells/μL"),("measurement","598 cells/μL"),
            ("measurement","50 copies/mL"),("measurement","94%"),("method","RT-PCR"),
        ],
        "hard",
    ),
    (
        "Cryo-electron microscopy at 3.2 Å resolution revealed the binding mechanism of inhibitor GX-401 "
        "to the active site of SARS-CoV-2 main protease (Mpro). The compound formed hydrogen bonds with "
        "Cys145 and His41 residues and hydrophobic contacts with Leu141, Pro168, and Ala191. Binding "
        "affinity measured by SPR was Kd = 0.8 nM with kon 4.2 × 10⁵ M⁻¹s⁻¹ and koff 3.4 × 10⁻⁴ s⁻¹.",
        [
            ("method","Cryo-electron microscopy"),("measurement","3.2 Å"),
            ("compound","GX-401"),("compound","SARS-CoV-2 main protease"),
            ("compound","Cys145"),("compound","His41"),("compound","Leu141"),
            ("method","SPR"),("property","Kd"),("measurement","0.8 nM"),
        ],
        "hard",
    ),
]

for text, pairs, diff in scientific:
    records.append(rec(text, pairs, "scientific", "science", diff, SCI))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 6 — news_ner  (15 long examples)
# ─────────────────────────────────────────────────────────────────────────────
NEWS = ["person","organization","location","date","event","role"]

news = [
    (
        "President Biden signed the $1.2 trillion Infrastructure Investment and Jobs Act into law on "
        "November 15, 2021, at the White House with bipartisan support. Senate Minority Leader Mitch "
        "McConnell, Transportation Secretary Pete Buttigieg, and Ohio Governor Mike DeWine attended the "
        "signing ceremony alongside Democratic and Republican lawmakers.",
        [
            ("role","President"),("person","Biden"),("event","signed the $1.2 trillion Infrastructure Investment and Jobs Act into law"),
            ("date","November 15, 2021"),("location","White House"),
            ("role","Senate Minority Leader"),("person","Mitch McConnell"),
            ("role","Transportation Secretary"),("person","Pete Buttigieg"),
            ("location","Ohio"),("role","Governor"),("person","Mike DeWine"),
        ],
        "hard",
    ),
    (
        "The International Monetary Fund revised its 2024 global GDP growth forecast upward to 3.2% on "
        "April 16, 2024, citing stronger-than-expected performance from the United States at 2.7% and India "
        "at 6.8%, while downgrading the Eurozone outlook to 0.8% due to sluggish growth in Germany. "
        "IMF Chief Economist Pierre-Olivier Gourinchas presented the World Economic Outlook in Washington D.C.",
        [
            ("organization","International Monetary Fund"),("date","2024"),("percentage","3.2%"),
            ("date","April 16, 2024"),
            ("location","United States"),("location","India"),("location","Eurozone"),("location","Germany"),
            ("role","IMF Chief Economist"),("person","Pierre-Olivier Gourinchas"),
            ("event","World Economic Outlook"),("location","Washington D.C."),
        ],
        "hard",
    ),
    (
        "Former President Donald Trump was convicted on all 34 felony counts of falsifying business records "
        "by a Manhattan jury on May 30, 2024, making him the first former U.S. president to be convicted "
        "of a felony. Judge Juan Merchan scheduled sentencing for July 11, 2024. Trump, 77, denied "
        "all charges and vowed to appeal the verdict.",
        [
            ("role","Former President"),("person","Donald Trump"),("event","convicted on all 34 felony counts"),
            ("location","Manhattan"),("date","May 30, 2024"),
            ("role","Judge"),("person","Juan Merchan"),("date","July 11, 2024"),
        ],
        "hard",
    ),
    (
        "SpaceX successfully launched its Starship spacecraft for the fourth test flight from Boca Chica, "
        "Texas, on June 6, 2024, with both the Super Heavy booster and Starship upper stage achieving "
        "controlled splashdowns for the first time. CEO Elon Musk called it 'a perfect flight' and "
        "announced the next orbital attempt is planned for late 2024.",
        [
            ("organization","SpaceX"),("event","launched its Starship spacecraft"),("location","Boca Chica, Texas"),
            ("date","June 6, 2024"),
            ("role","CEO"),("person","Elon Musk"),
        ],
        "medium",
    ),
    (
        "The G7 leaders' summit was held in Fasano, Italy, from June 13 to 15, 2024, hosted by Italian "
        "Prime Minister Giorgia Meloni. Leaders of the United States, United Kingdom, France, Germany, "
        "Canada, Japan, and the European Union discussed AI governance, climate change, and support for "
        "Ukraine. Ukrainian President Volodymyr Zelensky attended as a special guest.",
        [
            ("event","G7 leaders' summit"),("location","Fasano, Italy"),
            ("date","June 13 to 15, 2024"),
            ("location","Italy"),("role","Prime Minister"),("person","Giorgia Meloni"),
            ("location","United States"),("location","United Kingdom"),("location","France"),
            ("location","Germany"),("location","Canada"),("location","Japan"),("organization","European Union"),
            ("location","Ukraine"),("role","President"),("person","Volodymyr Zelensky"),
        ],
        "hard",
    ),
    (
        "The World Health Organization declared mpox a Public Health Emergency of International Concern "
        "on August 14, 2024, the second such declaration in two years following a surge of cases in the "
        "Democratic Republic of the Congo. WHO Director-General Tedros Adhanom Ghebreyesus said the "
        "outbreak had spread to over 116 countries.",
        [
            ("organization","World Health Organization"),("event","declared mpox a Public Health Emergency of International Concern"),
            ("date","August 14, 2024"),
            ("location","Democratic Republic of the Congo"),
            ("role","WHO Director-General"),("person","Tedros Adhanom Ghebreyesus"),
        ],
        "medium",
    ),
    (
        "Apple CEO Tim Cook unveiled the Apple Intelligence platform at WWDC 2024 in Cupertino, California, "
        "on June 10, 2024, integrating OpenAI's ChatGPT into Siri and iOS 18. Apple's stock rose 7.3% "
        "to $207.49 the following day. The features will be available on iPhone 15 Pro and M1 iPad models "
        "starting September 2024.",
        [
            ("organization","Apple"),("role","CEO"),("person","Tim Cook"),
            ("event","unveiled the Apple Intelligence platform"),("event","WWDC 2024"),
            ("location","Cupertino, California"),("date","June 10, 2024"),
            ("organization","OpenAI"),("date","September 2024"),
        ],
        "hard",
    ),
    (
        "French President Emmanuel Macron called a snap parliamentary election on June 9, 2024, after his "
        "Renaissance party suffered a heavy defeat to Marine Le Pen's National Rally party in the European "
        "Parliament elections. The first round was scheduled for June 30 and the second round for July 7, 2024 "
        "in France.",
        [
            ("location","French"),("role","President"),("person","Emmanuel Macron"),
            ("event","snap parliamentary election"),("date","June 9, 2024"),
            ("organization","Renaissance party"),("person","Marine Le Pen"),
            ("organization","National Rally party"),("organization","European Parliament"),
            ("date","June 30"),("date","July 7, 2024"),("location","France"),
        ],
        "hard",
    ),
    (
        "Researchers at MIT and Harvard Medical School announced the development of an mRNA cancer vaccine "
        "that showed 100% efficacy in preventing recurrence of pancreatic cancer in early Phase 1 trials "
        "published in Nature on May 10, 2023. The personalized neoantigen vaccine generated immune responses "
        "in all 16 patients and was developed in partnership with Moderna.",
        [
            ("organization","MIT"),("organization","Harvard Medical School"),
            ("event","development of an mRNA cancer vaccine"),("percentage","100%"),
            ("date","May 10, 2023"),("organization","Nature"),
            ("organization","Moderna"),
        ],
        "medium",
    ),
    (
        "Simone Biles won four gold medals at the Paris 2024 Olympic Games in the all-around, floor exercise, "
        "vault, and team competition events, becoming the most decorated American gymnast of all time with "
        "11 Olympic medals. Teammates Jordan Chiles and Suni Lee also contributed to the U.S. team gold "
        "on August 1, 2024.",
        [
            ("person","Simone Biles"),("event","Paris 2024 Olympic Games"),
            ("location","U.S."),("person","Jordan Chiles"),("person","Suni Lee"),
            ("date","August 1, 2024"),
        ],
        "medium",
    ),
    (
        "Prime Minister Narendra Modi was sworn in for a third consecutive term on June 9, 2024, in New Delhi, "
        "after the Bharatiya Janata Party-led National Democratic Alliance secured 293 seats in the Lok Sabha "
        "elections. President Droupadi Murmu administered the oath of office at Rashtrapati Bhavan.",
        [
            ("role","Prime Minister"),("person","Narendra Modi"),("date","June 9, 2024"),
            ("location","New Delhi"),("organization","Bharatiya Janata Party"),
            ("organization","National Democratic Alliance"),
            ("role","President"),("person","Droupadi Murmu"),
        ],
        "hard",
    ),
    (
        "The European Central Bank cut its key interest rates for the first time since 2019 on June 6, 2024, "
        "reducing the deposit facility rate by 25 basis points to 3.75%. ECB President Christine Lagarde "
        "signaled a cautious approach to further cuts, noting that inflation in the Eurozone remains "
        "at 2.6%, still above the 2% target.",
        [
            ("organization","European Central Bank"),("event","cut its key interest rates"),("date","June 6, 2024"),
            ("instrument","deposit facility rate"),("percentage","3.75%"),
            ("role","ECB President"),("person","Christine Lagarde"),
            ("location","Eurozone"),
        ],
        "hard",
    ),
    (
        "Boeing's 737 MAX 9 aircraft was grounded by the FAA on January 6, 2024, after an Alaska Airlines "
        "flight suffered a door plug blowout mid-flight over Portland, Oregon, injuring five passengers. "
        "Boeing CEO Dave Calhoun announced his resignation on March 25, 2024, amid mounting safety scrutiny. "
        "The FAA ordered Boeing to cap 737 MAX production at 38 planes per month.",
        [
            ("organization","Boeing"),("event","grounded"),("organization","FAA"),
            ("date","January 6, 2024"),("organization","Alaska Airlines"),
            ("location","Portland, Oregon"),
            ("role","Boeing CEO"),("person","Dave Calhoun"),("event","resignation"),
            ("date","March 25, 2024"),
        ],
        "hard",
    ),
    (
        "The United Nations Climate Change Conference COP28 was held in Dubai, United Arab Emirates, from "
        "November 30 to December 12, 2023. Under the presidency of Sultan Al Jaber, CEO of ADNOC, delegates "
        "from 197 countries agreed to transition away from fossil fuels and tripling global renewable energy "
        "capacity to 11,000 GW by 2030.",
        [
            ("organization","United Nations"),("event","COP28"),
            ("location","Dubai, United Arab Emirates"),
            ("date","November 30 to December 12, 2023"),
            ("person","Sultan Al Jaber"),("role","CEO"),("organization","ADNOC"),
        ],
        "hard",
    ),
    (
        "CERN scientists announced the detection of the Higgs boson decaying into a Z boson and a photon "
        "on June 12, 2023, based on data from the Large Hadron Collider's Run 2 at a center-of-mass energy "
        "of 13 TeV. The finding, published simultaneously in Physical Review Letters and the European "
        "Physical Journal, confirmed a key prediction of the Standard Model with 5-sigma significance.",
        [
            ("organization","CERN"),("event","detection of the Higgs boson"),
            ("date","June 12, 2023"),
            ("organization","Large Hadron Collider"),
            ("organization","Physical Review Letters"),
        ],
        "hard",
    ),
]

for text, pairs, diff in news:
    records.append(rec(text, pairs, "news_ner", "news", diff, NEWS))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 7 — ecommerce  (10 long examples)
# ─────────────────────────────────────────────────────────────────────────────
ECOM = ["brand","product","price","specification","availability","rating","category"]

ecommerce = [
    (
        "Apple MacBook Pro 16-inch (M3 Max chip, 36GB Unified Memory, 1TB SSD, Space Black) — $3,499.00. "
        "Ships free within 1–2 business days. In Stock. Rated 4.9 out of 5 by 3,841 customers. "
        "Features a 16.2-inch Liquid Retina XDR display, up to 22 hours battery life, and three "
        "Thunderbolt 4 ports. Compatible with macOS Sonoma.",
        [
            ("brand","Apple"),("product","MacBook Pro 16-inch"),
            ("specification","M3 Max chip"),("specification","36GB Unified Memory"),
            ("specification","1TB SSD"),("specification","Space Black"),
            ("price","$3,499.00"),("availability","Ships free within 1–2 business days"),
            ("availability","In Stock"),("rating","4.9 out of 5"),
            ("specification","16.2-inch Liquid Retina XDR display"),("specification","22 hours battery life"),
        ],
        "hard",
    ),
    (
        "Sony PlayStation 5 Disc Edition Console Bundle with Extra DualSense Wireless Controller (Midnight Black) "
        "and 12-Month PlayStation Plus membership. Price: $559.99 (Save $40 vs. buying separately). "
        "Free expedited delivery by Friday. Rated 4.8/5 by 24,102 reviews. Limited stock — only 6 left.",
        [
            ("brand","Sony"),("product","PlayStation 5 Disc Edition Console"),
            ("specification","Midnight Black"),
            ("price","$559.99"),("availability","Free expedited delivery by Friday"),
            ("rating","4.8/5"),("availability","only 6 left"),
        ],
        "hard",
    ),
    (
        "Samsung Galaxy S24 Ultra 512GB Titanium Black — Unlocked — $1,299.99. "
        "6.8-inch Dynamic AMOLED 2X 120Hz display. Snapdragon 8 Gen 3 processor. "
        "200MP main camera with 5x optical zoom. 5,000 mAh battery. IP68 water resistance. "
        "In Stock. Eligible for 24-month 0% APR financing. Rated 4.7/5 by 8,921 reviews.",
        [
            ("brand","Samsung"),("product","Galaxy S24 Ultra"),("specification","512GB"),
            ("specification","Titanium Black"),("price","$1,299.99"),
            ("specification","6.8-inch Dynamic AMOLED 2X 120Hz display"),
            ("specification","Snapdragon 8 Gen 3 processor"),
            ("specification","200MP main camera"),("specification","5,000 mAh battery"),
            ("specification","IP68 water resistance"),("availability","In Stock"),
            ("rating","4.7/5"),
        ],
        "hard",
    ),
    (
        "Bose QuietComfort Ultra Headphones — Wireless Noise Cancelling Over-Ear Headphones with "
        "Immersive Audio and CustomTune Technology — Black — $429.00. "
        "Up to 24 hours battery life. 2.5-hour charging time. "
        "Arrives by Tuesday if ordered within 3 hours. Rated 4.6 out of 5 by 5,214 reviewers.",
        [
            ("brand","Bose"),("product","QuietComfort Ultra Headphones"),
            ("category","Wireless Noise Cancelling Over-Ear Headphones"),
            ("specification","Black"),("price","$429.00"),
            ("specification","24 hours battery life"),("specification","2.5-hour charging time"),
            ("availability","Arrives by Tuesday if ordered within 3 hours"),("rating","4.6 out of 5"),
        ],
        "hard",
    ),
    (
        "LG OLED evo G4 Series 65-Inch Class 4K Smart TV (OLED65G4PSA) — $2,196.99. "
        "Powered by α11 AI Processor 4K. 120Hz native refresh rate. Dolby Vision IQ and Dolby Atmos. "
        "4x HDMI 2.1 ports (48Gbps). Wireless AI Surround Ready. "
        "In Stock — Delivery in 2–3 business days. Rated 4.8 stars by 1,203 customers.",
        [
            ("brand","LG"),("product","OLED evo G4 Series"),("specification","65-Inch"),
            ("category","4K Smart TV"),("specification","OLED65G4PSA"),("price","$2,196.99"),
            ("specification","α11 AI Processor 4K"),("specification","120Hz"),
            ("specification","4x HDMI 2.1 ports"),
            ("availability","Delivery in 2–3 business days"),("rating","4.8 stars"),
        ],
        "hard",
    ),
    (
        "Weber Genesis EX-335 Smart Gas Grill, 3-Burner, Natural Gas, Black — $1,399.00. "
        "615 sq in of primary cooking area. 57,600 BTU-per-hour input. "
        "iGrill 3 thermometer included. Compatible with Weber Connect Smart Grilling Hub. "
        "Usually ships within 3–5 business days. Rated 4.5 out of 5 by 892 reviews.",
        [
            ("brand","Weber"),("product","Genesis EX-335 Smart Gas Grill"),
            ("specification","3-Burner"),("specification","Natural Gas"),
            ("specification","Black"),("price","$1,399.00"),
            ("specification","615 sq in"),("specification","57,600 BTU-per-hour"),
            ("availability","Usually ships within 3–5 business days"),("rating","4.5 out of 5"),
        ],
        "hard",
    ),
    (
        "Garmin fēnix 7 Pro Sapphire Solar Multisport GPS Smartwatch — Carbon Gray DLC Titanium — $899.99. "
        "22-day battery life in smartwatch mode. Built-in LED flashlight. TOPO mapping. "
        "Health Snapshot, pulse oximeter, and stress tracking. Water resistant to 100 meters. "
        "In Stock. Free 2-day delivery. Rated 4.7/5 by 6,108 customers.",
        [
            ("brand","Garmin"),("product","fēnix 7 Pro Sapphire Solar"),
            ("category","Multisport GPS Smartwatch"),
            ("specification","Carbon Gray DLC Titanium"),("price","$899.99"),
            ("specification","22-day battery life"),("specification","Water resistant to 100 meters"),
            ("availability","In Stock"),("availability","Free 2-day delivery"),("rating","4.7/5"),
        ],
        "hard",
    ),
    (
        "DJI Air 3 Drone Fly More Combo (DJI RC 2) — $1,099.00. Dual primary cameras with 1/1.3-inch "
        "CMOS and 1/3-inch CMOS sensor. 4K/60fps HDR video. 46-minute max flight time. "
        "20 km transmission range. Omnidirectional obstacle sensing. "
        "In Stock. Estimated delivery June 28–30. Rated 4.8 out of 5 by 2,341 reviews.",
        [
            ("brand","DJI"),("product","Air 3 Drone Fly More Combo"),
            ("specification","DJI RC 2"),("price","$1,099.00"),
            ("specification","1/1.3-inch CMOS"),("specification","4K/60fps HDR video"),
            ("specification","46-minute max flight time"),("specification","20 km transmission range"),
            ("availability","In Stock"),("rating","4.8 out of 5"),
        ],
        "hard",
    ),
    (
        "Trek Domane SLR 9 eTap Gen 4 Road Bike — 56cm — Matte Dnister Black — $12,499.99. "
        "SRAM Red eTap AXS 2x12-speed wireless groupset. Bontrager Aeolus RSL 37 carbon wheels. "
        "IsoSpeed front and rear decoupler for enhanced comfort. "
        "Ships within 7–10 business days. Custom fit available at Trek dealers. "
        "Rated 5.0 out of 5 by 47 reviews.",
        [
            ("brand","Trek"),("product","Domane SLR 9 eTap Gen 4"),("category","Road Bike"),
            ("specification","56cm"),("specification","Matte Dnister Black"),("price","$12,499.99"),
            ("specification","SRAM Red eTap AXS 2x12-speed"),
            ("specification","Bontrager Aeolus RSL 37 carbon wheels"),
            ("availability","Ships within 7–10 business days"),("rating","5.0 out of 5"),
        ],
        "hard",
    ),
    (
        "Miele Complete C3 Kona Canister Vacuum Cleaner with STB305-3 Turbobrush, SBD285-3 AllTeQ "
        "floorhead and AirClean 3D Efficiency filter bag — Obsidian Black — $1,299.00. "
        "1,200W motor. 6-step suction control. 29.5 ft operating radius. Quietest 1,200W vacuum tested. "
        "Usually ships in 2 weeks. Rated 4.7 out of 5 by 1,876 customers.",
        [
            ("brand","Miele"),("product","Complete C3 Kona"),("category","Canister Vacuum Cleaner"),
            ("specification","Obsidian Black"),("price","$1,299.00"),
            ("specification","1,200W motor"),("specification","29.5 ft operating radius"),
            ("availability","Usually ships in 2 weeks"),("rating","4.7 out of 5"),
        ],
        "hard",
    ),
]

for text, pairs, diff in ecommerce:
    records.append(rec(text, pairs, "ecommerce", "ecommerce", diff, ECOM))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 8 — resume  (5 long examples)
# ─────────────────────────────────────────────────────────────────────────────
RESUME = ["person","skill","organization","role","date","education","location"]

resume = [
    (
        "Dr. Aisha Patel is a Principal Machine Learning Engineer at DeepMind in London, UK, with 12 years "
        "of experience in deep learning, reinforcement learning, and transformer architectures. She holds "
        "a Ph.D. in Computer Science from Oxford University (2015) and a B.Tech from IIT Bombay (2010). "
        "Previously she served as Staff Research Scientist at Google Brain from 2015 to 2021.",
        [
            ("person","Dr. Aisha Patel"),("role","Principal Machine Learning Engineer"),
            ("organization","DeepMind"),("location","London, UK"),
            ("skill","deep learning"),("skill","reinforcement learning"),("skill","transformer architectures"),
            ("education","Ph.D. in Computer Science"),("organization","Oxford University"),("date","2015"),
            ("organization","IIT Bombay"),("date","2010"),
            ("role","Staff Research Scientist"),("organization","Google Brain"),
            ("date","2015"),("date","2021"),
        ],
        "hard",
    ),
    (
        "Marcus Johnson is a Senior Vice President of Product at Stripe in San Francisco, California, "
        "overseeing a team of 85 product managers across payments infrastructure and developer tools. "
        "He holds an MBA from Wharton School of Business (2014) and B.S. Computer Science from "
        "Carnegie Mellon University (2009). Core skills include product strategy, API design, "
        "data analytics, and Agile program management. Certified Scrum Master (CSM) and PMP.",
        [
            ("person","Marcus Johnson"),("role","Senior Vice President of Product"),
            ("organization","Stripe"),("location","San Francisco, California"),
            ("education","MBA"),("organization","Wharton School of Business"),("date","2014"),
            ("education","B.S. Computer Science"),("organization","Carnegie Mellon University"),("date","2009"),
            ("skill","product strategy"),("skill","API design"),("skill","data analytics"),
            ("skill","Agile program management"),("skill","Scrum Master"),("skill","PMP"),
        ],
        "hard",
    ),
    (
        "Elena Rossi is a Chief Financial Officer at Fiat Chrysler Automobiles EMEA in Milan, Italy, "
        "with 20 years of experience in corporate finance, M&A transactions, and capital markets. "
        "She previously held CFO roles at Ferrari N.V. (2016–2019) and Pirelli & C. (2012–2016). "
        "Elena holds a Master in Finance from Bocconi University (2004) and is a CFA charterholder.",
        [
            ("person","Elena Rossi"),("role","Chief Financial Officer"),
            ("organization","Fiat Chrysler Automobiles EMEA"),("location","Milan, Italy"),
            ("skill","corporate finance"),("skill","M&A transactions"),("skill","capital markets"),
            ("role","CFO"),("organization","Ferrari N.V."),("date","2016"),("date","2019"),
            ("organization","Pirelli & C."),("date","2012"),("date","2016"),
            ("education","Master in Finance"),("organization","Bocconi University"),("date","2004"),
            ("skill","CFA"),
        ],
        "hard",
    ),
    (
        "James Liu is a DevOps Lead at Netflix in Los Gatos, California, specializing in Kubernetes, "
        "Terraform, AWS, CI/CD pipelines, and observability tooling using Prometheus and Grafana. "
        "He has deployed microservices handling 250M+ daily API requests across 5 regions. "
        "B.S. in Information Systems from UC San Diego (2016). "
        "AWS Certified Solutions Architect and Google Cloud Professional Data Engineer.",
        [
            ("person","James Liu"),("role","DevOps Lead"),("organization","Netflix"),
            ("location","Los Gatos, California"),
            ("skill","Kubernetes"),("skill","Terraform"),("skill","AWS"),
            ("skill","CI/CD pipelines"),("skill","Prometheus"),("skill","Grafana"),
            ("education","B.S. in Information Systems"),("organization","UC San Diego"),("date","2016"),
            ("skill","AWS Certified Solutions Architect"),("skill","Google Cloud Professional Data Engineer"),
        ],
        "hard",
    ),
    (
        "Dr. Fatima Al-Hassan is a Cardiothoracic Surgeon and Associate Professor at Johns Hopkins "
        "Hospital in Baltimore, Maryland, with specializations in minimally invasive cardiac surgery, "
        "robotic-assisted procedures, and heart valve repair. She completed her residency at Mayo Clinic "
        "from 2010 to 2015 and fellowship in Cardiothoracic Surgery at Cleveland Clinic from 2015 to 2017. "
        "Board-certified by the American Board of Thoracic Surgery since 2017.",
        [
            ("person","Dr. Fatima Al-Hassan"),("role","Cardiothoracic Surgeon"),
            ("role","Associate Professor"),("organization","Johns Hopkins Hospital"),
            ("location","Baltimore, Maryland"),
            ("skill","minimally invasive cardiac surgery"),("skill","robotic-assisted procedures"),
            ("skill","heart valve repair"),
            ("organization","Mayo Clinic"),("date","2010"),("date","2015"),
            ("organization","Cleveland Clinic"),("date","2015"),("date","2017"),
            ("organization","American Board of Thoracic Surgery"),("date","2017"),
        ],
        "hard",
    ),
]

for text, pairs, diff in resume:
    records.append(rec(text, pairs, "resume", "hr", diff, RESUME))

# ─────────────────────────────────────────────────────────────────────────────
# Write output
# ─────────────────────────────────────────────────────────────────────────────
out_path = Path("data/structured_extraction_long_100.jsonl")
with open(out_path, "w") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Wrote {len(records)} records to {out_path}")
subset_counts: dict[str, int] = {}
for r in records:
    s = r["metadata"]["subset"]
    subset_counts[s] = subset_counts.get(s, 0) + 1
for subset, count in subset_counts.items():
    print(f"  {subset}: {count}")
