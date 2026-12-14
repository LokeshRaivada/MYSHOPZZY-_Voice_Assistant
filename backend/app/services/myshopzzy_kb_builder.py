"""Build an organized, voice-optimized MyShopzzy DOCX knowledge base from MYSHOPZZY.docx.

Preserves 100% of authoritative product, pricing, FAQ, objection, qualification,
script, escalation, CRM, privacy, pronunciation, and contact facts from
``backend/data/MyShopzzy_Knowledge_Base.docx`` while pairing each coherent topic
with a concise ``Spoken Summary`` for real-time voice conversations.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from docx import Document as DocxDocument


DEFAULT_SOURCE_DOCX = (
    Path(__file__).resolve().parents[2] / "data" / "MyShopzzy_Knowledge_Base.docx"
)
DEFAULT_STRUCTURED_DOCX = (
    Path(__file__).resolve().parents[2] / "data" / "MyShopzzy_Structured_Voice_KB.docx"
)


@dataclass(frozen=True)
class KnowledgeTopic:
    topic_id: str
    category: str
    title: str
    common_questions: str
    spoken_summary: str
    source_section_keys: Tuple[str, ...]
    extra_notes: str = ""


_TOP_HEADING_RE = re.compile(r"^(\d+)\.\s+([A-Z0-9][A-Z0-9\s,&–\-/()?.'’]+)$")
_SUB_HEADING_RE = re.compile(r"^(\d+\.\d+)\s+([A-Z0-9][A-Z0-9\s,&–\-/()?.'’]+)$")
_OBJECTION_RE = re.compile(r"^(Objection\s+\d+)\s*:\s*(.+)$", re.IGNORECASE)
_FAQ_RE = re.compile(r"^(Q\d+)\.\s+(.+)$")


def parse_authoritative_docx(source_path: Path = DEFAULT_SOURCE_DOCX) -> Dict[str, str]:
    """Extract verbatim text blocks from ``MyShopzzy_Knowledge_Base.docx`` keyed by section/sub-key."""
    if not source_path.exists():
        raise FileNotFoundError(f"Authoritative MyShopzzy DOCX not found: {source_path}")

    doc = DocxDocument(str(source_path))
    paragraphs = [
        re.sub(r"\s+", " ", p.text or "").strip()
        for p in doc.paragraphs
        if re.sub(r"\s+", " ", p.text or "").strip()
    ]
    if not paragraphs:
        raise ValueError(f"Authoritative MyShopzzy DOCX is empty: {source_path}")

    sections: Dict[str, List[str]] = {"PREAMBLE": []}
    current_top = "PREAMBLE"
    current_sub: str | None = None

    # Also collect individual Q1..Q60 and Objection 1..10 blocks verbatim
    faqs: Dict[str, List[str]] = {}
    current_faq: str | None = None
    objections: Dict[str, List[str]] = {}
    current_obj: str | None = None

    # Pricing sub-blocks inside section 4
    pricing_sub: str | None = None
    pricing_blocks: Dict[str, List[str]] = {}
    pricing_headers = {
        "PRO PLAN": "4.PRO",
        "ADVANCE PLAN": "4.ADVANCE",
        "INTERNATIONAL PLAN": "4.INTERNATIONAL",
        "FREE TRIAL": "4.TRIAL",
        "PRICING GUIDELINES FOR THE VOICE AGENT": "4.GUIDELINES",
    }

    for line in paragraphs:
        top_m = _TOP_HEADING_RE.match(line)
        if top_m:
            current_top = f"SEC_{top_m.group(1)}"
            sections.setdefault(current_top, []).append(line)
            current_sub = None
            current_faq = None
            current_obj = None
            pricing_sub = None
            continue

        sub_m = _SUB_HEADING_RE.match(line)
        if sub_m:
            current_sub = f"SUB_{sub_m.group(1)}"
            sections.setdefault(current_sub, []).append(line)
            sections[current_top].append(line)
            current_faq = None
            current_obj = None
            pricing_sub = None
            continue

        sections[current_top].append(line)
        if current_sub:
            sections[current_sub].append(line)

        if current_top == "SEC_4":
            upper_line = line.upper()
            if upper_line in pricing_headers:
                pricing_sub = pricing_headers[upper_line]
                pricing_blocks.setdefault(pricing_sub, []).append(line)
            elif pricing_sub:
                pricing_blocks[pricing_sub].append(line)

        faq_m = _FAQ_RE.match(line)
        if current_top == "SEC_6" and faq_m:
            current_faq = faq_m.group(1).upper()
            faqs[current_faq] = [line]
            continue
        if current_top == "SEC_6" and current_faq:
            # Stop FAQ capture on sub-category header lines like "GENERAL QUESTIONS"
            if line.isupper() and "QUESTIONS" in line:
                current_faq = None
            else:
                faqs[current_faq].append(line)

        obj_m = _OBJECTION_RE.match(line)
        if current_top == "SEC_12" and obj_m:
            num_m = re.search(r"\d+", obj_m.group(1))
            if num_m:
                current_obj = f"OBJ_{num_m.group(0)}"
                objections[current_obj] = [line]
                continue
        if current_top == "SEC_12" and current_obj:
            objections[current_obj].append(line)

    merged: Dict[str, str] = {}
    for k, lines in sections.items():
        merged[k] = "\n".join(lines)
    for k, lines in pricing_blocks.items():
        merged[k] = "\n".join(lines)
    for k, lines in faqs.items():
        merged[k] = "\n".join(lines)
    for k, lines in objections.items():
        merged[k] = "\n".join(lines)

    # Validate critical sections exist
    required = [
        "SEC_1",
        "SEC_2",
        "SUB_3.1",
        "SUB_3.4",
        "SUB_3.13",
        "4.PRO",
        "4.ADVANCE",
        "4.INTERNATIONAL",
        "4.TRIAL",
        "Q1",
        "Q52",
        "Q53",
        "Q54",
        "OBJ_1",
        "SEC_13",
        "SEC_15",
        "SEC_18",
    ]
    missing = [key for key in required if key not in merged]
    if missing:
        raise ValueError(f"Source DOCX missing expected authoritative sections: {missing}")

    return merged


def _topic_catalog() -> Sequence[KnowledgeTopic]:
    """Curated topic map combining short spoken answers with verbatim source blocks."""
    return (
        KnowledgeTopic(
            topic_id="company_overview",
            category="Company Overview",
            title="About MyShopzzy & Who Can Use It",
            common_questions=(
                "What is MyShopzzy? Tell me about MyShopzzy. Who can use MyShopzzy? "
                "Why choose MyShopzzy? Is MyShopzzy for beginners, startups, retailers, "
                "clothing, jewellery, grocery, wholesalers, or Instagram/WhatsApp sellers?"
            ),
            spoken_summary=(
                "MyShopzzy is an all-in-one e-commerce platform that lets business owners build "
                "their own online store without any coding and manage products, orders, payments, "
                "shipping, customers, accounts, and even offline shop sales via POS from one dashboard."
            ),
            source_section_keys=("PREAMBLE", "SEC_1", "SEC_5", "Q1", "Q2", "Q3", "Q6", "Q7"),
        ),
        KnowledgeTopic(
            topic_id="contact_official",
            category="Company Contact",
            title="Official Website, Links & Support Contact Details",
            common_questions=(
                "What is MyShopzzy website URL? How can I contact MyShopzzy? "
                "Support email address, customer care phone number, features page, pricing page, FAQ link."
            ),
            spoken_summary=(
                "Our official website is myshopzzy.com, our support phone number is 7396298533, "
                "and our support email is shopzzysupport@heits.in."
            ),
            source_section_keys=("SEC_18",),
        ),
        KnowledgeTopic(
            topic_id="how_it_works",
            category="Onboarding Workflow",
            title="How MyShopzzy Works (9 Easy Steps)",
            common_questions=(
                "How does MyShopzzy work? How do I launch my store? How long or how many steps to set up "
                "an online store on MyShopzzy?"
            ),
            spoken_summary=(
                "Setting up on MyShopzzy follows nine simple steps: create your account, choose a store "
                "theme, add products, customize banners, connect payments and shipping, publish your link, "
                "and manage orders, POS, and accounts from one dashboard."
            ),
            source_section_keys=("SEC_2",),
        ),
        KnowledgeTopic(
            topic_id="pricing_all_plans",
            category="Pricing & Plans",
            title="MyShopzzy Annual Subscription Plans Overview (Pro, Advance, International)",
            common_questions=(
                "What are your plans and pricing? How much does MyShopzzy cost? "
                "Compare Pro Plan, Advance Plan, and International Plan prices. "
                "Do you have monthly plans or add-ons or hidden fees?"
            ),
            spoken_summary=(
                "MyShopzzy offers three annual subscription plans: the Pro plan at 1,999 rupees per year, "
                "the Advance plan at 2,999 rupees per year, and the International plan at 9,599 rupees per year. "
                "Monthly plans aren't listed in our current tariff, and add-ons or third-party fees are confirmed by our team."
            ),
            source_section_keys=("SUB_3.10", "4.GUIDELINES", "Q52", "Q53", "Q54"),
        ),
        KnowledgeTopic(
            topic_id="pricing_pro_plan",
            category="Pricing & Plans",
            title="Pro Plan Pricing & Suitability (₹1,999/year)",
            common_questions=(
                "What is the Pro plan price? Who is the Pro plan for? How much is Pro plan per month? "
                "Cheapest plan for beginners or new online store."
            ),
            spoken_summary=(
                "The Pro plan is 1,999 rupees per year, which works out to roughly 167 rupees a month, "
                "and it's ideal for beginners or new businesses launching an affordable online store with product and order management."
            ),
            source_section_keys=("4.PRO", "Q52"),
            extra_notes=(
                "Plan Recommendation Criterion (Section 9): Pro – ₹1,999/year is suitable for customers who "
                "are starting a new online business, want an affordable online store, need product and order management, "
                "and want to manage basic e-commerce operations. If the customer is a beginner, explain Pro first. "
                "Do not guarantee specific features are exclusive or included without plan comparison confirmation."
            ),
        ),
        KnowledgeTopic(
            topic_id="pricing_advance_plan",
            category="Pricing & Plans",
            title="Advance Plan Pricing & Suitability (₹2,999/year)",
            common_questions=(
                "What is the Advance plan price? Who should choose the Advance plan? "
                "Difference between Pro and Advance plan features."
            ),
            spoken_summary=(
                "The Advance plan is 2,999 rupees per year and suits growing businesses looking for additional "
                "capabilities. For an exact feature-by-feature comparison against Pro, our sales team can confirm the full breakdown."
            ),
            source_section_keys=("4.ADVANCE", "Q53"),
            extra_notes=(
                "Plan Recommendation Criterion (Section 9): Advance – ₹2,999/year is suitable for customers who "
                "want to grow their online business and need additional advanced functionality. The agent must verify "
                "exact feature differences via the team before promising a specific feature on Advance."
            ),
        ),
        KnowledgeTopic(
            topic_id="pricing_international_plan",
            category="Pricing & Plans",
            title="International Plan Pricing & Multi-Currency (₹9,599/year)",
            common_questions=(
                "What is the International plan price? Does MyShopzzy support multiple currencies, USD, INR, "
                "export, or international selling?"
            ),
            spoken_summary=(
                "The International plan is 9,599 rupees per year and supports both Indian Rupees and US Dollars "
                "for businesses wanting international selling capabilities. Our team can confirm exact international setup details."
            ),
            source_section_keys=("4.INTERNATIONAL", "Q54", "Q57"),
            extra_notes=(
                "Plan Recommendation Criterion (Section 9): International – ₹9,599/year is suitable for customers who "
                "need multiple currency support (INR and USD shown in dashboard) and international selling capabilities."
            ),
        ),
        KnowledgeTopic(
            topic_id="pricing_trial_gst_domain_charges",
            category="Pricing & Plans",
            title="15-Day Free Trial, Commission, Plan Upgrades, GST, Domain & Extra Charges",
            common_questions=(
                "Is there a free trial? What is the commission or 5% commission? Can I upgrade later? "
                "Is GST included in subscription price? Is custom domain included? Are there payment gateway or extra charges?"
            ),
            spoken_summary=(
                "Our public website lists a 15-day free trial with up to 25 product listings and a 5 percent sales commission, "
                "and you can upgrade plans or apply coupon codes from the dashboard. Exact GST, custom domain, payment gateway, "
                "and post-trial charges are best confirmed directly by our sales team."
            ),
            source_section_keys=("4.TRIAL", "4.GUIDELINES", "Q55", "Q56", "Q58", "Q59", "Q60"),
        ),
        KnowledgeTopic(
            topic_id="feature_product_variants_sku",
            category="Features",
            title="Product Management, Variants, Sizes/Weights, SKU, Barcode & MOQ",
            common_questions=(
                "How many images per product? Can I add product sizes, weights, litres, custom variants, "
                "separate SKU, barcode, variant stock, variant discounts, MOQ, product video or FAQs?"
            ),
            spoken_summary=(
                "You can upload up to 10 images per product and create custom variants like sizes, weights, or volumes, "
                "each with its own SKU, barcode, stock quantity, discount, and minimum order quantity."
            ),
            source_section_keys=(
                "SUB_3.1",
                "Q16",
                "Q19",
                "Q20",
                "Q21",
                "Q22",
                "Q23",
                "Q24",
                "Q25",
                "Q26",
                "Q27",
            ),
        ),
        KnowledgeTopic(
            topic_id="feature_categories_bulk_upload",
            category="Features",
            title="Categories (Up to 15 Main & 15 Subcategories) & Bulk Excel Product Upload",
            common_questions=(
                "How many categories and subcategories can I create? Can I upload products in bulk using Excel? "
                "Do I have to add products one by one?"
            ),
            spoken_summary=(
                "You can organize your catalog with up to 15 main categories and 15 subcategories, and if you have many "
                "products, you can upload your entire catalog at once using our bulk Excel sheet import."
            ),
            source_section_keys=("SUB_3.2", "SUB_3.11", "Q17", "Q18"),
        ),
        KnowledgeTopic(
            topic_id="feature_orders_shipping",
            category="Features",
            title="Order Management & Shipping Integrations (Shiprocket & Shipmozo)",
            common_questions=(
                "How do order management and delivery work? "
                "Does MyShopzzy support Shiprocket or Shipmozo? Can I update shipping IDs in bulk or track orders?"
            ),
            spoken_summary=(
                "MyShopzzy brings all your customer orders together in one clean dashboard so you do not have to search through chats, "
                "lets you update shipping IDs in bulk via Excel, and integrates with Shiprocket and Shipmozo for shipping labels and tracking."
            ),
            source_section_keys=("SUB_3.3", "SUB_3.13", "Q28", "Q29", "Q30", "Q31", "Q32", "Q33"),
        ),
        KnowledgeTopic(
            topic_id="feature_pos_offline_billing",
            category="Features",
            title="POS Point of Sale for Physical Shops & Offline Billing",
            common_questions=(
                "What is POS? Can I use MyShopzzy for my physical offline shop billing? "
                "Does POS support Cash, Card, UPI, Pay Later, GST, discounts, delivery charges, and custom items?"
            ),
            spoken_summary=(
                "Yes, MyShopzzy includes built-in POS billing for physical shops so you can generate GST bills with discounts "
                "and delivery charges and accept Cash, Card, UPI, or Pay Later alongside your online store."
            ),
            source_section_keys=("SUB_3.4", "Q34", "Q35", "Q36", "Q37", "Q38", "Q39", "Q40"),
        ),
        KnowledgeTopic(
            topic_id="feature_crm_abandoned_visitors",
            category="Features",
            title="Abandoned Orders Recovery, Customer Database & Visitor Lead Collection",
            common_questions=(
                "Does MyShopzzy track abandoned carts? Can I download customer data? "
                "Can I capture visitor names and phone numbers on my website?"
            ),
            spoken_summary=(
                "Yes, you can see customers who left items in their cart with their name, phone, and email to follow up, "
                "manage and download customer records, and enable visitor lead capture on your store."
            ),
            source_section_keys=("SUB_3.5", "SUB_3.6", "SUB_3.8", "Q41", "Q42", "Q43", "Q44"),
        ),
        KnowledgeTopic(
            topic_id="feature_accounts_employees",
            category="Features",
            title="Accounts, Sales Breakdown, Expense Tracking & Employee Permissions",
            common_questions=(
                "Can I track total sales, monthly sales, Cash/UPI/COD breakdown, and business expenses? "
                "Can I download financial reports? Can I add staff or employees and restrict access to accounts?"
            ),
            spoken_summary=(
                "Yes, the Accounts dashboard tracks your sales, payment breakdowns across Cash, Card, UPI, and COD, "
                "and business expenses with downloadable reports, while Employee permissions let you control what staff can access."
            ),
            source_section_keys=("SUB_3.7", "SUB_3.9", "Q46", "Q47", "Q48", "Q49", "Q50", "Q51"),
        ),
        KnowledgeTopic(
            topic_id="feature_storefront_themes_banners",
            category="Features",
            title="No-Code Website Design, Themes, Banners, Hello Bar, Videos & Testimonials",
            common_questions=(
                "Do I need coding? Can I customize themes, desktop and mobile banners, announcement bar, "
                "Hello Bar, contact number banner, product videos, or customer testimonials?"
            ),
            spoken_summary=(
                "You don't need any coding knowledge—you can pick a storefront theme, add desktop and mobile promotional banners, "
                "set a top Hello Bar announcement, show contact details, and embed product videos and customer testimonials."
            ),
            source_section_keys=(
                "SUB_3.14",
                "SUB_3.15",
                "SUB_3.16",
                "SUB_3.17",
                "SUB_3.18",
                "SUB_3.19",
                "Q4",
                "Q5",
                "Q8",
                "Q9",
                "Q10",
                "Q11",
                "Q12",
                "Q13",
                "Q14",
                "Q15",
            ),
        ),
        KnowledgeTopic(
            topic_id="feature_seo_gst_coupons_notifications",
            category="Features",
            title="SEO Settings, Tax & GST Configuration, Coupons & Customer Notifications",
            common_questions=(
                "Does MyShopzzy support SEO? Can I configure GST percentage or inclusive/exclusive tax? "
                "Can I create discount coupons? Does it send abandoned order or delivery notifications?"
            ),
            spoken_summary=(
                "Yes, MyShopzzy lets you manage SEO titles, descriptions, and URLs, configure your GST number and tax rules, "
                "create discount coupons with expiry limits, and send order, login, and abandoned-cart notifications."
            ),
            source_section_keys=("SUB_3.12", "SUB_3.20", "SUB_3.21", "SUB_3.22", "Q45"),
        ),
        KnowledgeTopic(
            topic_id="sales_discovery_qualification",
            category="Sales Process",
            title="Consultative Discovery Questions & Hot/Warm/Cold Lead Classification",
            common_questions=(
                "What questions should the AI ask a prospect? How to qualify business type, website, "
                "selling channels, POS, shipping, and classify Hot, Warm, or Cold leads?"
            ),
            spoken_summary=(
                "Understand the caller's business naturally before pitching by asking about their business type, "
                "current selling channels like shop or Instagram/WhatsApp, existing website, and main operational challenges, "
                "then classify lead temperature based on readiness and intent."
            ),
            source_section_keys=("SEC_7", "SEC_8", "SEC_14"),
        ),
        KnowledgeTopic(
            topic_id="sales_plan_recommendation_scripts",
            category="Sales Process",
            title="Plan Recommendation Strategy & Inbound/Outbound Call Flow",
            common_questions=(
                "Which MyShopzzy plan should I recommend? How to structure an inbound or outbound sales call "
                "without sounding like a script or FAQ bot?"
            ),
            spoken_summary=(
                "Recommend Pro at 1,999 rupees a year for beginners starting out online, Advance at 2,999 rupees a year "
                "for growing sellers needing extra capabilities, and International at 9,599 rupees a year when multi-currency "
                "selling is needed—always matched to actual caller needs."
            ),
            source_section_keys=("SEC_9", "SEC_10", "SEC_11"),
        ),
        KnowledgeTopic(
            topic_id="objections_channels_setup_price",
            category="Objection Handling",
            title="Objections 1–5: Instagram Selling, No Coding, High Price, Few Products, Existing Website",
            common_questions=(
                "I already sell on Instagram or WhatsApp. I don't know how to create a website. "
                "The price is too high. I don't have many products. I already have a website."
            ),
            spoken_summary=(
                "Handle each objection empathetically: keep selling on Instagram while sending buyers to your branded no-code store, "
                "start small and grow your catalog, compare gently if they already have a site, and note Pro works out to about "
                "167 rupees a month."
            ),
            source_section_keys=("OBJ_1", "OBJ_2", "OBJ_3", "OBJ_4", "OBJ_5"),
        ),
        KnowledgeTopic(
            topic_id="objections_demo_sales_commission_human",
            category="Objection Handling",
            title="Objections 6–10: Need Time, Demo Request, Sales Guarantee, Commission, Human Agent",
            common_questions=(
                "I need time to think. Can I see a demo? Is there any guarantee of sales? "
                "I don't want to pay commission. I want to speak with a human or sales team."
            ),
            spoken_summary=(
                "Never pressure or guarantee sales: respect their timeline, note the website mentions a 5 percent commission "
                "during the 15-day free trial with paid-plan terms confirmed by our team, and gladly offer a live demo or human callback."
            ),
            source_section_keys=("OBJ_6", "OBJ_7", "OBJ_8", "OBJ_9", "OBJ_10"),
        ),
        KnowledgeTopic(
            topic_id="rules_escalation_privacy_pronunciation",
            category="Governance & Voice Style",
            title="AI Agent Rules, 12 Escalation Triggers, Privacy Consent & Pronunciation",
            common_questions=(
                "When should the AI escalate to a human? What if the customer is angry or asks something unknown? "
                "What are the privacy rules and pronunciation rules?"
            ),
            spoken_summary=(
                "Speak like a helpful consultant rather than a pushy salesperson, escalate demos, purchases, custom pricing, "
                "refunds, migrations, and unverified comparisons to the human team with permission, never guarantee sales or ask "
                "for OTPs/cards, and pronounce MyShopzzy as My-Shop-zee."
            ),
            source_section_keys=("SEC_13", "SEC_15", "SEC_16", "SEC_17", "SEC_19"),
        ),
    )


def build_structured_myshopzzy_kb_docx(
    source_path: Path = DEFAULT_SOURCE_DOCX,
    output_path: Path = DEFAULT_STRUCTURED_DOCX,
) -> Path:
    """Create the voice-optimized structured MyShopzzy DOCX from ``MyShopzzy_Knowledge_Base.docx``."""
    parsed = parse_authoritative_docx(source_path)
    out_doc = DocxDocument()
    out_doc.add_paragraph("MYSHOPZZY AUTHORITATIVE STRUCTURED VOICE KNOWLEDGE BASE")
    out_doc.add_paragraph(
        "Source: MYSHOPZZY.docx | Official Website: https://www.myshopzzy.com/ | "
        "Support Email: shopzzysupport@heits.in | Phone: 7396298533"
    )

    for topic in _topic_catalog():
        out_doc.add_paragraph(f"KB_TOPIC: {topic.category} | {topic.title}")
        out_doc.add_paragraph(f"Topic ID: {topic.topic_id}")
        out_doc.add_paragraph(f"Common Customer Questions: {topic.common_questions}")
        out_doc.add_paragraph(f"Spoken Summary: {topic.spoken_summary}")
        out_doc.add_paragraph("Complete Reference Details:")
        for sec_key in topic.source_section_keys:
            block = parsed.get(sec_key)
            if not block:
                raise KeyError(f"Expected source section {sec_key} missing for topic {topic.topic_id}")
            for line in block.splitlines():
                if line.strip():
                    out_doc.add_paragraph(line.strip())
        if topic.extra_notes:
            out_doc.add_paragraph(topic.extra_notes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(str(output_path))
    return output_path


if __name__ == "__main__":
    written = build_structured_myshopzzy_kb_docx()
    print(f"Generated structured MyShopzzy KB at: {written}")
