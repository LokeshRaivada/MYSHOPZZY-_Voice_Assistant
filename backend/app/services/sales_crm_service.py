"""Deterministic MyShopzzy sales lead qualification, plan recommendation, and CRM field extractor."""

import re
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy.orm import Session

from app.models.customer import Customer

_BUSINESS_TYPE_RULES = (
    ("1 Gram Jewellery", ("1 gram", "one gram", "imitation jewellery", "gold plated")),
    ("Jewellery", ("jewellery", "jewelry", "bangles", "necklace", "earrings", "నగల", "నగలు", "ज्वेलरी", "गहने")),
    ("Clothing & Fashion", ("clothing", "apparel", "fashion", "boutique", "saree", "dress", "garment", "textile", "బట్టల", "బట్టలు", "చీర", "వస్త్ర", "कपड़े", "कपड़ों", "कपड़ा", "कपडा", "साड़ी", "वस्त्र")),
    ("Footwear", ("footwear", "shoes", "sandals", "chappal", "जूते", "फुटवियर", "చెప్పులు")),
    ("Cosmetics & Beauty", ("cosmetics", "beauty", "skincare", "makeup", "कॉस्मेटिक", "కాస్మెటిక్")),
    ("Grocery & Food", ("grocery", "supermarket", "kirana", "organic", "snacks", "food", "किराना", "కిరాణా")),
    ("Electronics", ("electronics", "mobiles", "gadgets", "accessories")),
    ("Furniture & Home Decor", ("furniture", "home decor", "handicraft", "decor")),
    ("Wholesale / Manufacturer", ("wholesale", "wholesaler", "manufacturer", "factory", "bulk")),
)

_CHANNEL_RULES = (
    ("Instagram", ("instagram", "insta", "reels", "इंस्टाग्राम", "ఇన్‌స్టాగ్రామ్")),
    ("WhatsApp", ("whatsapp", "what's app", "व्हाट्सएप", "వాట్సాప్")),
    ("Offline Shop", ("offline", "physical shop", "walk-in", "walk in", "pos", "counter", "billing", "दुकान", "దుకాణం")),
)

_NO_WEBSITE_CUES = (
    "no website",
    "do not have a website",
    "don't have a website",
    "dont have a website",
    "without a website",
    "no site",
    "don't have website",
    "do not have website",
    "वेबसाइट नहीं",
    "వెబ్‌సైట్ లేదు",
)

_REQUIREMENT_RULES = (
    ("Online Store", ("online store", "website", "create store", "sell online", "ఆన్‌లైన్ స్టోర్", "ऑनलाइन स्टोर")),
    ("Offline POS Billing", ("pos", "point of sale", "offline sales", "offline billing", "cash", "upi", "pay later")),
    ("Product Variants & SKU", ("variant", "size", "weight", "sku", "moq", "barcode", "stock", "inventory")),
    ("Shipping Integration", ("shiprocket", "shipmozo", "shipping", "delivery", "tracking", "courier")),
    ("Bulk Excel Upload", ("bulk upload", "excel", "import products")),
    ("Multi-Currency / International", ("international", "usd", "multiple currencies", "export", "abroad")),
    ("GST & Accounts", ("gst", "tax", "accounts", "expense", "reports")),
)


def extract_sales_crm_insights(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    """Extract Hot/Warm/Cold classification, business details, plan fit, and callback requests."""
    customer_turns = [
        (m.get("content") or m.get("text") or "").strip()
        for m in messages
        if (m.get("speaker") or m.get("role") or "").lower() in {"customer", "user"}
    ]
    all_turns = [(m.get("content") or m.get("text") or "").strip() for m in messages]
    customer_text = " ".join(customer_turns).lower()
    full_text = " ".join(all_turns).lower()

    business_type: Optional[str] = None
    for label, keywords in _BUSINESS_TYPE_RULES:
        if any(k in customer_text for k in keywords):
            business_type = label
            break

    channels = [label for label, keywords in _CHANNEL_RULES if any(k in customer_text for k in keywords)]
    if not any(neg in customer_text for neg in _NO_WEBSITE_CUES) and any(
        w in customer_text for w in ("existing website", "already have a website", "shopify", "woocommerce", "my website", "have a website", "built it on")
    ):
        channels.append("Existing Website")

    _cold_cues_early = ("not interested", "no need", "just checking", "just looking", "exploring only", "don't want")
    is_cold_decline_only = any(c in customer_text for c in _cold_cues_early) and "demo" not in customer_text and "callback" not in customer_text
    req_source = customer_text if is_cold_decline_only else full_text
    requirements = [label for label, keywords in _REQUIREMENT_RULES if any(k in req_source for k in keywords)]

    # Plan matching
    interested_plan: Optional[str] = None
    if "international" in customer_text or "9599" in customer_text or "9,599" in customer_text or "usd" in customer_text:
        interested_plan = "International"
    elif "advance" in customer_text or "2999" in customer_text or "2,999" in customer_text:
        interested_plan = "Advance"
    elif "pro plan" in customer_text or "1999" in customer_text or "1,999" in customer_text:
        interested_plan = "Pro"

    recommended_plan: Optional[str] = interested_plan
    if recommended_plan is None:
        if "Multi-Currency / International" in requirements:
            recommended_plan = "International"
        elif any(r in requirements for r in ("Offline POS Billing", "Bulk Excel Upload", "Shipping Integration")):
            recommended_plan = "Advance"
        elif business_type or "Online Store" in requirements:
            recommended_plan = "Pro"

    # Callback / demo intent
    callback_requested = any(
        phrase in customer_text
        for phrase in (
            "demo",
            "callback",
            "call back",
            "call me",
            "human",
            "sales team",
            "agent",
            "representative",
            "డెమో",
            "కాల్ బ్యాక్",
            "डेमो",
            "कॉल बैक",
        )
    )
    time_match = re.search(
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|today|tomorrow|evening|morning|afternoon|\d{1,2}(?::\d{2})?\s*(?:am|pm))\b",
        customer_text,
        re.IGNORECASE,
    )
    callback_time = time_match.group(0).strip().title() if (callback_requested and time_match) else None

    # Hot / Warm / Cold lead classification (Section 8 of MYSHOPZZY.docx)
    cold_cues = ("not interested", "no need", "just checking", "just looking", "exploring only", "don't want")
    hot_cues = (
        "start today",
        "create my store",
        "want to buy",
        "subscribe",
        "sign up",
        "how to pay",
        "demo",
        "callback",
        "call me",
        "1999",
        "1,999",
        "2999",
        "2,999",
        "9599",
        "9,599",
        "pro plan",
        "advance plan",
        "international plan",
        "pricing",
        "price",
    )
    if any(c in customer_text for c in cold_cues):
        lead_status = "Cold"
    elif callback_requested or any(h in customer_text for h in hot_cues):
        lead_status = "Hot"
    elif business_type or channels or requirements:
        lead_status = "Warm"
    else:
        lead_status = "Cold" if len(customer_turns) <= 1 else "Warm"

    if callback_requested and "demo" in customer_text:
        call_outcome = "Demo Scheduled"
    elif callback_requested:
        call_outcome = "Callback Requested"
    elif lead_status == "Hot":
        call_outcome = "Interested - Plan Shared"
    elif lead_status == "Cold":
        call_outcome = "Exploring / No Immediate Need"
    else:
        call_outcome = "Information Shared"

    product_match = re.search(r"\b(\d+\s*(?:to|-)\s*\d+|\d+\+?)\s*(?:products|items|skus)\b", customer_text, re.IGNORECASE)
    product_count = product_match.group(0) if product_match else None

    return {
        "business_type": business_type,
        "selling_channels": ", ".join(channels) if channels else None,
        "product_count": product_count,
        "business_requirements": ", ".join(requirements) if requirements else None,
        "interested_plan": interested_plan,
        "recommended_plan": recommended_plan,
        "lead_status": lead_status,
        "call_outcome": call_outcome,
        "callback_requested": callback_requested,
        "callback_preferred_time": callback_time,
        "follow_up_status": "Scheduled" if callback_requested else ("Pending" if lead_status in {"Hot", "Warm"} else "None"),
    }


def apply_crm_insights_to_customer(
    db: Session,
    customer_id: Optional[UUID],
    insights: Dict[str, Any],
    *,
    summary_text: Optional[str] = None,
) -> None:
    """Persist non-empty extracted MyShopzzy sales CRM fields onto the Customer lead record."""
    if customer_id is None or not insights:
        return
    customer = db.get(Customer, customer_id)
    if customer is None:
        return

    updated = False
    _lead_rank = {"Cold": 1, "Warm": 2, "Hot": 3}
    for field in (
        "business_type",
        "selling_channels",
        "product_count",
        "business_requirements",
        "interested_plan",
        "recommended_plan",
        "follow_up_status",
        "callback_preferred_time",
    ):
        val = insights.get(field)
        if val:
            setattr(customer, field, val)
            updated = True

    new_lead = insights.get("lead_status")
    cur_lead = getattr(customer, "lead_status", None) or "Cold"
    has_prior_outcome = bool(getattr(customer, "call_outcome", None))
    if new_lead and (not has_prior_outcome or _lead_rank.get(new_lead, 0) >= _lead_rank.get(cur_lead, 0)):
        customer.lead_status = new_lead
        updated = True

    new_outcome = insights.get("call_outcome")
    if new_outcome and (new_outcome == "Demo Scheduled" or not customer.call_outcome):
        customer.call_outcome = new_outcome
        updated = True

    if insights.get("callback_requested"):
        customer.callback_requested = True
        updated = True

    if insights.get("business_type") and not customer.enquiry_category:
        customer.enquiry_category = f"{insights['business_type']} Sales"
        updated = True
    elif insights.get("recommended_plan") and (not customer.enquiry_category or customer.enquiry_category in {"Voice Assistant", "Text Chat"}):
        customer.enquiry_category = f"MyShopzzy {insights['recommended_plan']} Plan"
        updated = True

    if summary_text:
        customer.previous_summary = summary_text
        updated = True

    if updated:
        db.add(customer)
        db.commit()
