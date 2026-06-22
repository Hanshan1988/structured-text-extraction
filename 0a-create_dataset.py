"""
Generate structured_extraction_100.jsonl — 100 labeled extraction examples
spanning 8 subsets across medical, legal, financial, scientific, news, e-commerce,
and resume domains.  Char intervals are computed from the text, matching the
langextract JSONL schema used by run_medical_example.py.

Inspired by public benchmarks: BC5CDR (medical), CoNLL-2003 / OntoNotes (news),
CHEMDNER (chemistry), FiNER-139 (finance), and legal NER corpora.
"""

import json
import uuid
from pathlib import Path


def make_extractions(text: str, pairs: list[tuple[str, str]]) -> list[dict]:
    """
    pairs: [(extraction_class, extraction_text), ...]
    Finds each fragment independently, skips already-used spans, then sorts
    results by start position so output matches text order.
    """
    used_spans: set[tuple[int, int]] = set()
    result = []
    for cls, frag in pairs:
        search_from = 0
        while True:
            idx = text.find(frag, search_from)
            if idx == -1:
                raise ValueError(
                    f"Fragment not found in text:\n  text={text!r}\n  frag={frag!r}"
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


def make_record(text, pairs, subset, domain, difficulty, extraction_classes):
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
        },
    }


records = []

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 1 — medical_medication  (15 examples)
# Classes: medication, dosage, route, frequency, duration
# Inspired by: BC5CDR, n2c2 medication NER shared tasks
# ─────────────────────────────────────────────────────────────────────────────
MED_CLASSES = ["medication", "dosage", "route", "frequency", "duration"]

med_med = [
    ("Patient took 400 mg PO Ibuprofen q4h for two days.",
     [("dosage","400 mg"),("route","PO"),("medication","Ibuprofen"),
      ("frequency","q4h"),("duration","for two days")], "easy"),

    ("Administer 500 mg IV Vancomycin every 8 hours for 10 days.",
     [("dosage","500 mg"),("route","IV"),("medication","Vancomycin"),
      ("frequency","every 8 hours"),("duration","for 10 days")], "easy"),

    ("Give Amoxicillin 250 mg orally three times a day for five days.",
     [("medication","Amoxicillin"),("dosage","250 mg"),("route","orally"),
      ("frequency","three times a day"),("duration","for five days")], "easy"),

    ("Prescribe Metformin 500 mg PO twice daily with meals indefinitely.",
     [("medication","Metformin"),("dosage","500 mg"),("route","PO"),
      ("frequency","twice daily")], "easy"),

    ("Patient received Morphine 10 mg IV push once for acute pain.",
     [("medication","Morphine"),("dosage","10 mg"),("route","IV"),
      ("frequency","once")], "easy"),

    ("Apply Hydrocortisone cream 1% topically twice daily for one week.",
     [("medication","Hydrocortisone cream"),("dosage","1%"),("route","topically"),
      ("frequency","twice daily"),("duration","for one week")], "easy"),

    ("Start Atenolol 25 mg PO once daily for chronic hypertension.",
     [("medication","Atenolol"),("dosage","25 mg"),("route","PO"),
      ("frequency","once daily")], "easy"),

    ("Administer Prednisone 40 mg orally every morning for three days.",
     [("medication","Prednisone"),("dosage","40 mg"),("route","orally"),
      ("frequency","every morning"),("duration","for three days")], "easy"),

    ("Patient was given Aspirin 81 mg PO daily as long-term therapy.",
     [("medication","Aspirin"),("dosage","81 mg"),("route","PO"),
      ("frequency","daily")], "easy"),

    ("Infuse Heparin 5000 units IV bolus over 30 minutes stat.",
     [("medication","Heparin"),("dosage","5000 units"),("route","IV"),
      ("duration","over 30 minutes")], "medium"),

    ("Prescribe Ciprofloxacin 500 mg PO BID for urinary tract infection for seven days.",
     [("medication","Ciprofloxacin"),("dosage","500 mg"),("route","PO"),
      ("frequency","BID"),("duration","for seven days")], "medium"),

    ("Apply Triamcinolone 0.1% cream topically TID for two weeks.",
     [("medication","Triamcinolone"),("dosage","0.1%"),("route","topically"),
      ("frequency","TID"),("duration","for two weeks")], "medium"),

    ("Administer Ondansetron 4 mg IV once before surgery.",
     [("medication","Ondansetron"),("dosage","4 mg"),("route","IV"),
      ("frequency","once")], "easy"),

    ("Start Levothyroxine 50 mcg PO once daily in the morning.",
     [("medication","Levothyroxine"),("dosage","50 mcg"),("route","PO"),
      ("frequency","once daily")], "easy"),

    ("Patient received Cefazolin 1 g IV before surgical incision as a single prophylactic dose.",
     [("medication","Cefazolin"),("dosage","1 g"),("route","IV"),
      ("frequency","single")], "medium"),
]

for text, pairs, diff in med_med:
    records.append(make_record(text, pairs, "medical_medication", "medical", diff, MED_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 2 — medical_clinical  (15 examples)
# Classes: symptom, diagnosis, procedure, lab_test, lab_value, anatomy, finding
# Inspired by: NCBI disease corpus, JNLPBA, i2b2 clinical NLP challenges
# ─────────────────────────────────────────────────────────────────────────────
CLIN_CLASSES = ["symptom","diagnosis","procedure","lab_test","lab_value","anatomy","finding"]

med_clin = [
    ("The patient presents with fever, productive cough, and dyspnea on exertion.",
     [("symptom","fever"),("symptom","productive cough"),("symptom","dyspnea on exertion")], "easy"),

    ("CT scan revealed a 2.3 cm pulmonary nodule in the right upper lobe.",
     [("procedure","CT scan"),("finding","2.3 cm pulmonary nodule"),("anatomy","right upper lobe")], "easy"),

    ("Diagnosis confirmed as Type 2 diabetes mellitus with HbA1c of 8.2%.",
     [("diagnosis","Type 2 diabetes mellitus"),("lab_test","HbA1c"),("lab_value","8.2%")], "easy"),

    ("Patient underwent appendectomy following acute appendicitis with peritonitis.",
     [("procedure","appendectomy"),("diagnosis","acute appendicitis"),("diagnosis","peritonitis")], "easy"),

    ("Blood pressure was 145/92 mmHg with heart rate of 88 bpm and oxygen saturation of 97%.",
     [("lab_test","Blood pressure"),("lab_value","145/92 mmHg"),("lab_test","heart rate"),
      ("lab_value","88 bpm"),("lab_test","oxygen saturation"),("lab_value","97%")], "medium"),

    ("Echocardiogram showed ejection fraction of 35% consistent with systolic heart failure.",
     [("procedure","Echocardiogram"),("lab_test","ejection fraction"),("lab_value","35%"),
      ("diagnosis","systolic heart failure")], "easy"),

    ("Patient complained of severe headache, nausea, and photophobia for three days.",
     [("symptom","severe headache"),("symptom","nausea"),("symptom","photophobia")], "easy"),

    ("MRI of the brain demonstrated a 1.5 cm lesion in the left temporal lobe.",
     [("procedure","MRI"),("anatomy","brain"),("finding","1.5 cm lesion"),
      ("anatomy","left temporal lobe")], "easy"),

    ("Serum creatinine was 2.4 mg/dL and eGFR was 28 mL/min, indicating stage 4 chronic kidney disease.",
     [("lab_test","Serum creatinine"),("lab_value","2.4 mg/dL"),("lab_test","eGFR"),
      ("lab_value","28 mL/min"),("diagnosis","stage 4 chronic kidney disease")], "medium"),

    ("Wound culture grew Staphylococcus aureus sensitive to methicillin.",
     [("procedure","Wound culture"),("finding","Staphylococcus aureus")], "medium"),

    ("Chest X-ray revealed bilateral infiltrates and pleural effusion on the right side.",
     [("procedure","Chest X-ray"),("finding","bilateral infiltrates"),
      ("finding","pleural effusion"),("anatomy","right side")], "easy"),

    ("Patient reported progressive shortness of breath and bilateral ankle swelling over two weeks.",
     [("symptom","shortness of breath"),("symptom","bilateral ankle swelling")], "easy"),

    ("Lumbar puncture showed elevated protein of 85 mg/dL and lymphocytosis of 120 cells/μL.",
     [("procedure","Lumbar puncture"),("lab_test","protein"),("lab_value","85 mg/dL"),
      ("finding","lymphocytosis"),("lab_value","120 cells/μL")], "medium"),

    ("EKG demonstrated ST elevation in leads V1-V4, consistent with acute anterior STEMI.",
     [("procedure","EKG"),("finding","ST elevation"),("anatomy","leads V1-V4"),
      ("diagnosis","acute anterior STEMI")], "hard"),

    ("Total cholesterol was 245 mg/dL, LDL 168 mg/dL, HDL 38 mg/dL, and triglycerides 192 mg/dL.",
     [("lab_test","Total cholesterol"),("lab_value","245 mg/dL"),("lab_test","LDL"),
      ("lab_value","168 mg/dL"),("lab_test","HDL"),("lab_value","38 mg/dL"),
      ("lab_test","triglycerides"),("lab_value","192 mg/dL")], "hard"),
]

for text, pairs, diff in med_clin:
    records.append(make_record(text, pairs, "medical_clinical", "medical", diff, CLIN_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 3 — legal  (15 examples)
# Classes: party, date, obligation, condition, jurisdiction, penalty, term
# Inspired by: Legal NER corpora (Indian courts, German federal courts), CUAD
# ─────────────────────────────────────────────────────────────────────────────
LEGAL_CLASSES = ["party","date","obligation","condition","jurisdiction","penalty","term"]

legal = [
    ("This Agreement is entered into by Acme Corporation, a Delaware corporation, and XYZ Inc., a California LLC, effective as of January 1, 2024.",
     [("party","Acme Corporation"),("party","XYZ Inc."),("date","January 1, 2024")], "easy"),

    ("The Contractor shall deliver all work products within thirty (30) days of written notice from the Client.",
     [("party","Contractor"),("obligation","deliver all work products"),
      ("term","thirty (30) days"),("party","Client")], "easy"),

    ("Either party may terminate this Agreement upon sixty (60) days written notice for any reason.",
     [("condition","terminate this Agreement"),("term","sixty (60) days")], "medium"),

    ("This Agreement shall be governed by the laws of the State of New York, without regard to its conflict of law provisions.",
     [("jurisdiction","State of New York")], "easy"),

    ("In the event of breach, the non-breaching party may seek liquidated damages of $50,000 per occurrence.",
     [("condition","breach"),("party","non-breaching party"),
      ("obligation","seek liquidated damages"),("penalty","$50,000 per occurrence")], "medium"),

    ("The Licensee agrees to pay a royalty of 5% on all net sales derived from use of the Licensed Patents.",
     [("party","Licensee"),("obligation","pay a royalty"),("penalty","5%")], "medium"),

    ("Employee covenants not to compete within a radius of 50 miles for a period of two years following termination.",
     [("party","Employee"),("obligation","not to compete"),
      ("condition","radius of 50 miles"),("term","two years"),
      ("condition","following termination")], "hard"),

    ("The parties agree to submit any dispute to binding arbitration in San Francisco, California under AAA rules.",
     [("obligation","submit any dispute to binding arbitration"),
      ("jurisdiction","San Francisco, California")], "medium"),

    ("The Seller warrants that goods shall be free from defects for a period of twelve months from date of delivery.",
     [("party","Seller"),("obligation","free from defects"),("term","twelve months")], "easy"),

    ("In the United States District Court for the Southern District of New York, Plaintiff John Smith v. Defendant ABC Bank.",
     [("jurisdiction","United States District Court for the Southern District of New York"),
      ("party","John Smith"),("party","ABC Bank")], "medium"),

    ("The lease term shall commence on March 1, 2024 and expire on February 28, 2025.",
     [("date","March 1, 2024"),("date","February 28, 2025")], "easy"),

    ("Tenant shall pay monthly rent of $3,500 on the first day of each calendar month.",
     [("party","Tenant"),("obligation","pay monthly rent"),("penalty","$3,500")], "easy"),

    ("This contract is void if the total project cost exceeds $1,000,000.",
     [("condition","total project cost exceeds $1,000,000")], "medium"),

    ("The Buyer shall have a right of first refusal on any sale of the Property at 123 Main Street.",
     [("party","Buyer"),("obligation","right of first refusal")], "medium"),

    ("Any failure to make payment within 30 days shall result in interest charges of 1.5% per month.",
     [("condition","failure to make payment within 30 days"),
      ("penalty","interest charges of 1.5% per month")], "medium"),
]

for text, pairs, diff in legal:
    records.append(make_record(text, pairs, "legal", "legal", diff, LEGAL_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 4 — financial  (15 examples)
# Classes: organization, amount, date, instrument, event, percentage, person
# Inspired by: FiNER-139, FLUE benchmark, FinNER, SEC filings NER
# ─────────────────────────────────────────────────────────────────────────────
FIN_CLASSES = ["organization","amount","date","instrument","event","percentage","person"]

financial = [
    ("Apple Inc. reported revenue of $119.6 billion for Q4 2023, up 8% year-over-year.",
     [("organization","Apple Inc."),("amount","$119.6 billion"),
      ("date","Q4 2023"),("percentage","8%")], "easy"),

    ("The Federal Reserve raised interest rates by 25 basis points to a range of 5.25%-5.50% on July 26, 2023.",
     [("organization","Federal Reserve"),("event","raised interest rates"),
      ("amount","25 basis points"),("date","July 26, 2023")], "medium"),

    ("Goldman Sachs acquired Credit Suisse's asset management business for $3.5 billion in March 2024.",
     [("organization","Goldman Sachs"),("organization","Credit Suisse"),
      ("event","acquired"),("amount","$3.5 billion"),("date","March 2024")], "easy"),

    ("Tesla issued $2 billion in convertible notes due 2027 at a coupon rate of 2.375%.",
     [("organization","Tesla"),("amount","$2 billion"),("instrument","convertible notes"),
      ("date","2027"),("percentage","2.375%")], "medium"),

    ("Warren Buffett's Berkshire Hathaway disclosed a new position of 8.9 million shares in Occidental Petroleum.",
     [("person","Warren Buffett"),("organization","Berkshire Hathaway"),
      ("amount","8.9 million shares"),("organization","Occidental Petroleum")], "medium"),

    ("The S&P 500 declined 1.8% on Friday, closing at 4,510.32 amid rising Treasury yields.",
     [("instrument","S&P 500"),("percentage","1.8%"),("amount","4,510.32")], "easy"),

    ("Microsoft announced a $75 billion all-cash acquisition of Activision Blizzard on January 18, 2022.",
     [("organization","Microsoft"),("amount","$75 billion"),("event","acquisition"),
      ("organization","Activision Blizzard"),("date","January 18, 2022")], "easy"),

    ("JPMorgan Chase posted net income of $14.3 billion in the second quarter, beating estimates by $2.1 billion.",
     [("organization","JPMorgan Chase"),("amount","$14.3 billion"),("amount","$2.1 billion")], "medium"),

    ("The 10-year Treasury yield rose to 4.87%, the highest level since August 2007.",
     [("instrument","10-year Treasury"),("percentage","4.87%"),("date","August 2007")], "medium"),

    ("Alphabet's Google Cloud division saw revenues grow 22% to $8.4 billion in Q3 2023.",
     [("organization","Alphabet"),("percentage","22%"),("amount","$8.4 billion"),("date","Q3 2023")], "medium"),

    ("BlackRock completed the acquisition of Global Infrastructure Partners for $12.5 billion on October 1, 2024.",
     [("organization","BlackRock"),("event","acquisition"),
      ("organization","Global Infrastructure Partners"),
      ("amount","$12.5 billion"),("date","October 1, 2024")], "easy"),

    ("Elon Musk sold 19.5 million shares of Tesla stock for total proceeds of approximately $16.4 billion.",
     [("person","Elon Musk"),("amount","19.5 million shares"),("organization","Tesla"),
      ("amount","$16.4 billion")], "medium"),

    ("The ECB kept benchmark interest rates unchanged at 4.5% at its December 14, 2023 meeting.",
     [("organization","ECB"),("event","kept benchmark interest rates unchanged"),
      ("percentage","4.5%"),("date","December 14, 2023")], "easy"),

    ("Amazon Web Services revenue reached $23.4 billion in Q2 2024, representing 17% year-over-year growth.",
     [("organization","Amazon Web Services"),("amount","$23.4 billion"),
      ("date","Q2 2024"),("percentage","17%")], "easy"),

    ("The 2-year Treasury hit 5.05% while the 10-year sat at 4.58%, a spread of 47 basis points.",
     [("instrument","2-year Treasury"),("percentage","5.05%"),
      ("instrument","10-year"),("percentage","4.58%"),("amount","47 basis points")], "hard"),
]

for text, pairs, diff in financial:
    records.append(make_record(text, pairs, "financial", "finance", diff, FIN_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 5 — scientific  (10 examples)
# Classes: compound, measurement, method, organism, property, reaction
# Inspired by: CHEMDNER, BioNER, MedMentions, SciERC
# ─────────────────────────────────────────────────────────────────────────────
SCI_CLASSES = ["compound","measurement","method","organism","property","reaction"]

scientific = [
    ("The reaction of ethylene glycol with terephthalic acid at 280°C yields polyethylene terephthalate with molecular weight of 20,000 g/mol.",
     [("compound","ethylene glycol"),("compound","terephthalic acid"),("measurement","280°C"),
      ("reaction","yields"),("compound","polyethylene terephthalate"),("measurement","20,000 g/mol")], "medium"),

    ("E. coli cultures were grown in LB broth at 37°C with shaking at 200 rpm until OD600 reached 0.6.",
     [("organism","E. coli"),("method","LB broth"),("measurement","37°C"),
      ("measurement","200 rpm"),("property","OD600"),("measurement","0.6")], "medium"),

    ("Sodium hydroxide (NaOH, 2M) was added to hydrochloric acid (HCl, 1M) to achieve pH 7.4 at room temperature.",
     [("compound","Sodium hydroxide"),("compound","NaOH"),("measurement","2M"),
      ("compound","hydrochloric acid"),("compound","HCl"),("measurement","1M"),
      ("measurement","pH 7.4")], "medium"),

    ("The compound showed an IC50 of 12.4 nM against EGFR kinase and demonstrated 95% inhibition at 100 nM.",
     [("property","IC50"),("measurement","12.4 nM"),("compound","EGFR kinase"),
      ("measurement","95%"),("measurement","100 nM")], "hard"),

    ("CRISPR-Cas9 was used to knock out the BRCA1 gene in MCF-7 breast cancer cells.",
     [("method","CRISPR-Cas9"),("compound","BRCA1 gene"),("organism","MCF-7 breast cancer cells")], "medium"),

    ("Protein was purified by size-exclusion chromatography yielding 2.3 mg/mL at >98% purity confirmed by SDS-PAGE.",
     [("method","size-exclusion chromatography"),("measurement","2.3 mg/mL"),
      ("measurement",">98%"),("method","SDS-PAGE")], "medium"),

    ("Atmospheric CO2 concentrations reached 421 ppm in May 2023, the highest level in 4 million years.",
     [("compound","CO2"),("measurement","421 ppm")], "easy"),

    ("Differential scanning calorimetry revealed a melting point of 184°C and a glass transition temperature of 78°C.",
     [("method","Differential scanning calorimetry"),("property","melting point"),
      ("measurement","184°C"),("property","glass transition temperature"),("measurement","78°C")], "medium"),

    ("Nanoparticles had a hydrodynamic diameter of 85 nm with a polydispersity index of 0.12 measured by DLS.",
     [("measurement","85 nm"),("property","polydispersity index"),
      ("measurement","0.12"),("method","DLS")], "hard"),

    ("Western blot detected elevated expression of p53 and phosphorylated Akt in HeLa cells treated with doxorubicin.",
     [("method","Western blot"),("compound","p53"),("compound","phosphorylated Akt"),
      ("organism","HeLa cells"),("compound","doxorubicin")], "medium"),
]

for text, pairs, diff in scientific:
    records.append(make_record(text, pairs, "scientific", "science", diff, SCI_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 6 — news_ner  (15 examples)
# Classes: person, organization, location, date, event, role
# Inspired by: CoNLL-2003, OntoNotes 5.0 (18 entity types), ACE 2005
# ─────────────────────────────────────────────────────────────────────────────
NEWS_CLASSES = ["person","organization","location","date","event","role"]

news = [
    ("President Joe Biden signed the Inflation Reduction Act at the White House on August 16, 2022.",
     [("role","President"),("person","Joe Biden"),("event","signed the Inflation Reduction Act"),
      ("location","White House"),("date","August 16, 2022")], "easy"),

    ("Elon Musk completed his $44 billion acquisition of Twitter on October 27, 2022.",
     [("person","Elon Musk"),("event","acquisition of Twitter"),("date","October 27, 2022")], "easy"),

    ("The FIFA World Cup 2022 was held in Qatar from November 20 to December 18, 2022, with Argentina winning the final against France.",
     [("event","FIFA World Cup 2022"),("location","Qatar"),
      ("date","November 20 to December 18, 2022"),
      ("organization","Argentina"),("organization","France")], "medium"),

    ("Prime Minister Rishi Sunak announced a snap election in the UK on July 4, 2024.",
     [("role","Prime Minister"),("person","Rishi Sunak"),("event","snap election"),
      ("location","UK"),("date","July 4, 2024")], "easy"),

    ("OpenAI CEO Sam Altman was briefly ousted from the company by the board on November 17, 2023.",
     [("organization","OpenAI"),("role","CEO"),("person","Sam Altman"),
      ("event","ousted from the company"),("date","November 17, 2023")], "medium"),

    ("A 7.8 magnitude earthquake struck southeastern Turkey and northern Syria on February 6, 2023, killing over 50,000 people.",
     [("event","7.8 magnitude earthquake"),("location","southeastern Turkey"),
      ("location","northern Syria"),("date","February 6, 2023")], "medium"),

    ("NASA's Artemis I mission successfully launched from Kennedy Space Center on November 16, 2022.",
     [("organization","NASA"),("event","Artemis I mission"),
      ("location","Kennedy Space Center"),("date","November 16, 2022")], "easy"),

    ("The UN Security Council voted to impose sanctions on North Korea following its ballistic missile test.",
     [("organization","UN Security Council"),("event","impose sanctions"),
      ("location","North Korea")], "easy"),

    ("Supreme Court Justice Ketanji Brown Jackson was confirmed by the Senate on April 7, 2022.",
     [("role","Supreme Court Justice"),("person","Ketanji Brown Jackson"),
      ("organization","Senate"),("date","April 7, 2022")], "easy"),

    ("Scientists at CERN announced the discovery of a new subatomic particle in Geneva, Switzerland on July 4, 2012.",
     [("organization","CERN"),("event","discovery of a new subatomic particle"),
      ("location","Geneva, Switzerland"),("date","July 4, 2012")], "easy"),

    ("Ukrainian President Volodymyr Zelensky addressed the European Parliament in Brussels on March 1, 2022.",
     [("location","Ukrainian"),("role","President"),("person","Volodymyr Zelensky"),
      ("organization","European Parliament"),("location","Brussels"),("date","March 1, 2022")], "medium"),

    ("The Bank of England raised interest rates to 5.25% on August 3, 2023, the highest level in 15 years.",
     [("organization","Bank of England"),("event","raised interest rates"),
      ("date","August 3, 2023")], "easy"),

    ("Meta Platforms reported a net income of $14.02 billion for Q2 2023.",
     [("organization","Meta Platforms"),("date","Q2 2023")], "easy"),

    ("South Korean filmmaker Bong Joon-ho won the Academy Award for Best Director for Parasite at the 92nd Oscars in Los Angeles.",
     [("location","South Korean"),("role","filmmaker"),("person","Bong Joon-ho"),
      ("event","Academy Award for Best Director"),
      ("event","92nd Oscars"),("location","Los Angeles")], "hard"),

    ("Amazon founder Jeff Bezos stepped down as CEO on July 5, 2021, handing the role to Andy Jassy.",
     [("organization","Amazon"),("role","founder"),("person","Jeff Bezos"),
      ("role","CEO"),("date","July 5, 2021"),("person","Andy Jassy")], "medium"),
]

for text, pairs, diff in news:
    records.append(make_record(text, pairs, "news_ner", "news", diff, NEWS_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 7 — ecommerce  (10 examples)
# Classes: brand, product, price, specification, availability, rating, category
# Inspired by: product listing extraction, e-commerce attribute NER
# ─────────────────────────────────────────────────────────────────────────────
ECOM_CLASSES = ["brand","product","price","specification","availability","rating","category"]

ecommerce = [
    ("Apple iPhone 15 Pro Max 256GB Space Black $1,199 — In Stock — 4.8 stars from 2,345 reviews.",
     [("brand","Apple"),("product","iPhone 15 Pro Max"),("specification","256GB"),
      ("specification","Space Black"),("price","$1,199"),
      ("availability","In Stock"),("rating","4.8 stars")], "easy"),

    ("Sony WH-1000XM5 Wireless Noise Canceling Headphones $279.99 Ships in 2-3 business days Rated 4.6/5.",
     [("brand","Sony"),("product","WH-1000XM5"),
      ("category","Wireless Noise Canceling Headphones"),("price","$279.99"),
      ("availability","Ships in 2-3 business days"),("rating","4.6/5")], "easy"),

    ("ASUS ROG Strix G16 Gaming Laptop Intel Core i9-13980HX NVIDIA RTX 4090 32GB RAM 1TB SSD $3,499 — In Stock.",
     [("brand","ASUS"),("product","ROG Strix G16"),("category","Gaming Laptop"),
      ("specification","Intel Core i9-13980HX"),("specification","NVIDIA RTX 4090"),
      ("specification","32GB RAM"),("specification","1TB SSD"),
      ("price","$3,499"),("availability","In Stock")], "hard"),

    ("Dyson V15 Detect Cordless Vacuum Cleaner Nickel/Yellow $749.99 Currently unavailable.",
     [("brand","Dyson"),("product","V15 Detect"),("category","Cordless Vacuum Cleaner"),
      ("price","$749.99"),("availability","Currently unavailable")], "easy"),

    ("Samsung 65-inch QLED 4K Smart TV Model QN65Q80C $1,097.99 Free delivery Rated 4.5 out of 5 by 891 customers.",
     [("brand","Samsung"),("specification","65-inch"),("product","QLED 4K Smart TV"),
      ("specification","QN65Q80C"),("price","$1,097.99"),
      ("availability","Free delivery"),("rating","4.5 out of 5")], "medium"),

    ("Nike Air Max 270 Running Shoes Men's Size 10 Black/White $135.00 Only 3 left in stock.",
     [("brand","Nike"),("product","Air Max 270"),("category","Running Shoes"),
      ("specification","Men's Size 10"),("specification","Black/White"),
      ("price","$135.00"),("availability","Only 3 left in stock")], "medium"),

    ("Instant Pot Duo 7-in-1 Electric Pressure Cooker 8 Quart $89.99 Rated 4.7 by over 100,000 customers.",
     [("brand","Instant Pot"),("product","Duo 7-in-1"),
      ("category","Electric Pressure Cooker"),("specification","8 Quart"),
      ("price","$89.99"),("rating","4.7")], "medium"),

    ("LG C3 55-inch OLED evo 4K Smart TV ThinQ AI $996.99 In Stock.",
     [("brand","LG"),("product","C3"),("specification","55-inch"),
      ("category","OLED evo 4K Smart TV"),("price","$996.99"),("availability","In Stock")], "easy"),

    ("Nikon Z 50 Mirrorless Camera with 16-50mm and 50-250mm Lenses DX-format $1,296.95 Ships in 1-2 days 4.9/5 stars.",
     [("brand","Nikon"),("product","Z 50"),("category","Mirrorless Camera"),
      ("specification","DX-format"),("price","$1,296.95"),
      ("availability","Ships in 1-2 days"),("rating","4.9/5 stars")], "medium"),

    ("Vitamix 5200 Blender Professional-Grade 64 oz Container $349.95 Usually ships in 2-3 days Rated 4.8/5 by 12,481 reviewers.",
     [("brand","Vitamix"),("product","5200 Blender"),("category","Professional-Grade"),
      ("specification","64 oz"),("price","$349.95"),
      ("availability","Usually ships in 2-3 days"),("rating","4.8/5")], "medium"),
]

for text, pairs, diff in ecommerce:
    records.append(make_record(text, pairs, "ecommerce", "ecommerce", diff, ECOM_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# SUBSET 8 — resume  (5 examples)
# Classes: person, skill, organization, role, date, education, location
# Inspired by: resume NER, LinkedIn profile extraction tasks
# ─────────────────────────────────────────────────────────────────────────────
RESUME_CLASSES = ["person","skill","organization","role","date","education","location"]

resume = [
    ("Sarah Chen, Senior Software Engineer at Google with 8 years of experience in Python, Kubernetes, and distributed systems.",
     [("person","Sarah Chen"),("role","Senior Software Engineer"),("organization","Google"),
      ("skill","Python"),("skill","Kubernetes"),("skill","distributed systems")], "easy"),

    ("B.S. in Computer Science from MIT (2018) and M.S. in Machine Learning from Stanford University (2020).",
     [("education","B.S. in Computer Science"),("organization","MIT"),("date","2018"),
      ("education","M.S. in Machine Learning"),("organization","Stanford University"),("date","2020")], "easy"),

    ("Previously Lead Data Scientist at Facebook from June 2019 to March 2022, leading a team of 12 engineers.",
     [("role","Lead Data Scientist"),("organization","Facebook"),
      ("date","June 2019"),("date","March 2022")], "easy"),

    ("Proficient in React, TypeScript, GraphQL, and AWS; deployed microservices handling 5M+ daily requests.",
     [("skill","React"),("skill","TypeScript"),("skill","GraphQL"),("skill","AWS")], "easy"),

    ("PMP-certified Project Manager in New York with expertise in Agile/Scrum, stakeholder management, and $2M+ budget control.",
     [("skill","PMP"),("role","Project Manager"),("location","New York"),
      ("skill","Agile/Scrum"),("skill","stakeholder management")], "medium"),
]

for text, pairs, diff in resume:
    records.append(make_record(text, pairs, "resume", "hr", diff, RESUME_CLASSES))

# ─────────────────────────────────────────────────────────────────────────────
# Write output
# ─────────────────────────────────────────────────────────────────────────────
out_path = Path("data/structured_extraction_100.jsonl")
with open(out_path, "w") as f:
    for rec in records:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"Wrote {len(records)} records to {out_path}")

subset_counts = {}
for r in records:
    s = r["metadata"]["subset"]
    subset_counts[s] = subset_counts.get(s, 0) + 1
for subset, count in subset_counts.items():
    print(f"  {subset}: {count}")
