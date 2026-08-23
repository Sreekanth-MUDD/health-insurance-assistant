"""
Enterprise Multi-Page Document Generator Script.

Generates realistic 12-page enterprise health plan policy manuals (.docx and .txt)
containing page headers ("Page X of 12"), company logos, confidentiality footers,
document control IDs, table matrices, and noise across 12 full pages.
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH


def create_12_page_enterprise_policy_docx():
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "enterprise_docs"))
    os.makedirs(output_dir, exist_ok=True)
    docx_path = os.path.join(output_dir, "Enterprise_Health_Plan_Medical_Policy_2026.docx")

    doc = docx.Document()

    # Header & Footer (Noise)
    section = doc.sections[0]
    header = section.header
    hp = header.paragraphs[0]
    hp.text = "[LOGO: GLOBAL HEALTHCARE INC.] | CONFIDENTIAL HEALTH PLAN MEDICAL POLICY MANUAL\nDOCUMENT CONTROL ID: GHP-2026-MP99"
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.text = "Page {PAGE} of {NUMPAGES} | Copyright © 2026 Global Healthcare Insurance Inc. All Rights Reserved. Confidential."
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # Title
    title_p = doc.add_paragraph()
    run = title_p.add_run("GLOBAL HEALTHCARE INC. ENTERPRISE MEDICAL COVERAGE POLICY MANUAL 2026")
    run.bold = True
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(30, 41, 59)
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # 12 Detailed Pages of Policy Content with Headers, Footers, Tables, and Noise
    pages_content = [
        ("PAGE 1: GENERAL POLICY FRAMEWORK & SCOPE", 
         "SECTION 1.1: OVERVIEW & ENTERPRISE GOVERNANCE\n"
         "Global Healthcare Inc. establishes evidence-based clinical coverage guidelines for prior authorization requests. "
         "This enterprise policy applies to all Commercial PPO, HMO, Medicare Advantage, and ERISA self-funded plans.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 1 of 12 | Copyright © 2026. All rights reserved.\n\n"
         "Coverage decisions are rendered in accordance with National Coverage Determinations (NCDs), Local Coverage Determinations (LCDs), "
         "and peer-reviewed clinical literature."),

        ("PAGE 2: ORTHOPEDIC JOINT SURGERY POLICY (MP-102 & MP-103)", 
         "SECTION 2.1: TOTAL KNEE & HIP ARTHROPLASTY COVERAGE CRITERIA\n"
         "Elective primary total knee arthroplasty (CPT 27447) and total hip arthroplasty (CPT 27130) are medically necessary when:\n"
         "1. Advanced radiological disease (Grade 3/4 Kellgren-Lawrence) is documented via weight-bearing X-ray or MRI within 6 months.\n"
         "2. Refractory pain causing functional impairment (inability to walk > 100 yards, climb stairs, or perform ADLs).\n"
         "3. Completion of at least 12 weeks of conservative physical therapy (knee) or 8 weeks (hip).\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 2 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 3: PHYSICAL THERAPY VERIFICATION PROTOCOL (CG-012)", 
         "SECTION 3.1: REHABILITATION ATTENDANCE & OUTCOME STANDARDS\n"
         "Supervised Physical Therapy (PT) must be verified through provider attendance logs demonstrating minimum 2 sessions per week.\n"
         "Progress notes must document objective functional metric improvements (e.g. WOMAC score, Range of Motion, VAS pain scale).\n"
         "Incomplete treatment (< 75% of required weeks) results in Prior Authorization PEND status pending clinical justification.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 3 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 4: SPINAL SURGERY & LUMBAR FUSION POLICY (MP-204)", 
         "SECTION 4.1: LUMBAR SPINAL ARTHRODESIS MEDICAL NECESSITY\n"
         "Lumbar spinal fusion (CPT 22558, 22612) requires ALL of the following:\n"
         "1. Radiologically confirmed spinal instability, high-grade spondylolisthesis (Grade II+), or severe disc herniation with stenosis.\n"
         "2. Documented persistent radicular pain or neurogenic claudication refractory to 6 consecutive months (24-26 weeks) of conservative treatment.\n"
         "3. Formal psychological clearance evaluation for elective spinal surgery.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 4 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 5: CARDIOLOGY & DIAGNOSTIC IMAGING POLICY (MP-305)", 
         "SECTION 5.1: CARDIAC MAGNETIC RESONANCE IMAGING (CMR)\n"
         "Cardiac MRI (CPT 75561) is covered for complex cardiomyopathy, myocardial viability assessment, or congenital heart disease evaluation.\n"
         "ABSOLUTE SAFETY CONTRAINDICATION: Non-MRI conditional pacemakers, metallic orbital fragments, or automated defibrillators trigger immediate denial/exclusion.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 5 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 6: NEUROLOGY & CERVICAL SPINE IMAGING POLICY (MP-306)", 
         "SECTION 6.1: CERVICAL SPINE MRI INDICATIONS\n"
         "Cervical Spine MRI (CPT 72141) is medically necessary when patient demonstrates:\n"
         "1. Progressive motor weakness or radiculopathy radiating down upper extremity.\n"
         "2. Persistence of neck pain despite 6 weeks of documented conservative cervical physical therapy.\n"
         "3. Suspicion of spinal cord myelopathy or trauma.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 6 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 7: BARIATRIC SURGERY & METABOLIC COVERAGE (MP-402)", 
         "SECTION 7.1: ROUX-EN-Y & SLEEVE GASTRECTOMY CRITERIA\n"
         "Bariatric surgery (CPT 43775, 43644) is covered for individuals with:\n"
         "1. BMI ≥ 40 kg/m², or BMI 35-39.9 kg/m² with major co-morbidity (type 2 diabetes, severe sleep apnea, refractory hypertension).\n"
         "2. Documented 6-month multidisciplinary non-surgical weight loss program.\n"
         "3. Comprehensive psychological evaluation and nutritional consultation.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 7 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 8: ONCOLOGY & PET SCAN IMAGING CRITERIA (MP-501)", 
         "SECTION 8.1: POSITRON EMISSION TOMOGRAPHY (PET) SCAN COVERAGE\n"
         "Whole-body PET/CT scan (CPT 78815) is covered for initial staging, restaging, or treatment response evaluation of solid tumors.\n"
         "Routine surveillance without clinical suspicion of recurrence is NOT covered.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 8 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 9: EXPERIMENTAL & INVESTIGATIONAL TREATMENT EXCLUSIONS", 
         "SECTION 9.1: GENERAL PLAN EXCLUSIONS & NON-COVERED SERVICES\n"
         "The following procedures are excluded from coverage across all health benefit plans:\n"
         "1. Unproven biological joint resurfacing or stem cell injections for joint disease.\n"
         "2. Cosmetic procedures lacking reconstructive or functional necessity.\n"
         "3. Genetic screening tests lacking established clinical utility guidelines.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 9 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 10: PRIOR AUTHORIZATION SUBMISSION CHECKLIST MATRIX", 
         "SECTION 10.1: REQUIRED DOCUMENTATION BY SPECIALTY\n"
         "Orthopedics: Operating plan, X-Ray/MRI report (< 6 mo), PT attendance logs (8-12 weeks).\n"
         "Spine Surgery: MRI/CT scan, 6-month PT records, psychological clearance.\n"
         "Cardiology: ECG, Echocardiogram, safety screening questionnaire.\n"
         "Bariatric: 6-month weight log, dietitian notes, psych clearance.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 10 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 11: PEER REVIEW & APPEALS PROTOCOL", 
         "SECTION 11.1: MEDICAL DIRECTOR REVIEW & RECONSIDERATION\n"
         "If a Prior Authorization request is pended or denied, the treating provider may request a Peer-to-Peer consultation with a Medical Director within 14 calendar days.\n"
         "Formal written appeals must be submitted within 180 days with additional clinical evidence.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 11 of 12 | Copyright © 2026. All rights reserved."),

        ("PAGE 12: GLOSSARY OF CLINICAL TERMS & CODING MATRIX", 
         "SECTION 12.1: DEFINITIONS & REVISION HISTORY\n"
         "ADLs: Activities of Daily Living | BMI: Body Mass Index | CPT: Current Procedural Terminology | ICD-10: International Classification of Diseases 10th Revision.\n"
         "Policy Effective Date: January 1, 2026 | Annual Revision Approved by Medical Policy Committee.\n\n"
         "[NOISE_HEADER: CONFIDENTIAL HEALTH PLAN INC. - DOCUMENT CONTROL ID: HP-2026-X99]\n"
         "Page 12 of 12 | Copyright © 2026. All rights reserved.")
    ]

    for title, body in pages_content:
        p = doc.add_paragraph()
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(13)
        run.font.color.rgb = RGBColor(37, 99, 235)
        
        doc.add_paragraph(body)
        doc.add_page_break()

    doc.save(docx_path)
    print(f"Successfully generated 12-page enterprise policy DOCX at: {docx_path}")
    return docx_path


if __name__ == "__main__":
    create_12_page_enterprise_policy_docx()
