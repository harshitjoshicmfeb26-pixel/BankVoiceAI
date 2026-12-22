import difflib
import logging
import os
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from sqlmodel import Session, select
from sqlalchemy import text
from pgvector.sqlalchemy import Vector
from models import BankKnowledgeChunk
from database import engine

_rag_logger = logging.getLogger("bankvoiceai.rag")

DEFAULT_RAG_TOP_K = 3
# Relative cutoff: drop secondary candidates scoring below 35% of the top chunk's RRF score
# so unrelated chunks do not dilute multi-chunk context while keeping two-part answers intact.
RELATIVE_SCORE_CUTOFF = 0.35
# Minimum dense cosine similarity required when sparse lexical score is zero (tightened to
# reject off-topic queries like "share price of the bank" on MiniLM without lexical hits).
DENSE_ONLY_SIM_FLOOR = 0.48
DEFAULT_POLICY_LAST_UPDATED = "2026-12-22"
_KB_DIR = Path(__file__).resolve().parent / "data" / "knowledge_base"

_DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def get_rag_top_k() -> int:
    raw = os.getenv("RAG_TOP_K", str(DEFAULT_RAG_TOP_K)).strip()
    try:
        val = int(raw)
        if 1 <= val <= 10:
            return val
    except ValueError:
        pass
    _rag_logger.warning("Invalid RAG_TOP_K=%r; falling back to %d", raw, DEFAULT_RAG_TOP_K)
    return DEFAULT_RAG_TOP_K


def _read_doc_last_updated(doc_id: str) -> str:
    md_path = _KB_DIR / f"{doc_id}.md"
    if md_path.is_file():
        try:
            text_body = md_path.read_text(encoding="utf-8")
            m = re.search(r"Last updated:\s*([0-9]{4}-[0-9]{2}-[0-9]{2})", text_body, re.IGNORECASE)
            if m:
                return m.group(1).strip()
        except OSError:
            pass
    return DEFAULT_POLICY_LAST_UPDATED


def format_policy_date_note(last_updated: Optional[str]) -> str:
    date_str = (last_updated or DEFAULT_POLICY_LAST_UPDATED).strip()
    return f"(Bank policy as of {date_str})"

# 18 Curated Multilingual Knowledge Chunks derived from data/knowledge_base/
KNOWLEDGE_CHUNKS = [
    # --- Interest Rates & Charges ---
    {
        "doc_id": "interest_rates_and_charges",
        "category": "rates",
        "title": "Savings Account Interest Rates",
        "content_en": "NidhiVani AI savings accounts earn 3.00% p.a. for balances up to ₹1,00,000 (₹1 Lakh), 3.50% for ₹1,00,000 to ₹10,00,000 (₹10 Lakhs), and 4.00% for balances above ₹10,00,000. Interest is calculated on daily closing balance and credited quarterly.",
        "content_hi": "निधिवानी एआई बचत खाते पर ₹1 लाख तक के बैलेंस पर 3.00% वार्षिक, ₹1 लाख से ₹10 लाख पर 3.50% और ₹10 लाख से अधिक पर 4.00% ब्याज मिलता है। ब्याज की गणना दैनिक आधार पर होती है और हर तिमाही खाते में जमा की जाती है।",
        "content_mr": "निधिवानी एआय बचत खात्यावर ₹1 लाखांपर्यंतच्या शिल्लकीवर 3.00% वार्षिक, ₹1 लाख ते ₹10 लाखांवर 3.50% आणि ₹10 लाखांपेक्षा जास्त रकमेवर 4.00% व्याज मिळते. व्याज तिमाही आधारावर खात्यात जमा केले जाते.",
        "keywords": "savings saving account interest rate balance quarterly interest rates बचत बचत खाते ब्याज दर व्याज शिल्लक सेविंग्स"
    },
    {
        "doc_id": "interest_rates_and_charges",
        "category": "rates",
        "title": "Fixed Deposit (FD) Slabs & Senior Citizen Bonus",
        "content_en": "Our Fixed Deposit rates are: 1 Year yields 6.80% p.a., 3 Years yields 7.10% (our highest standard rate), and 5 Years Tax Saver yields 6.50%. Senior citizens (aged 60+) receive an additional 0.50% bonus across all slabs: 1 Year yields 7.30% p.a., 3 Years yields 7.60% p.a., and 5 Years Tax Saver yields 7.00% p.a.",
        "content_hi": "हमारी फिक्स्ड डिपॉजिट (FD) दरें: 1 साल के लिए 6.80%, 3 साल के लिए 7.10% (सर्वोच्च मानक दर), और 5 साल के टैक्स सेवर पर 6.50% है। 60 वर्ष से अधिक के वरिष्ठ नागरिकों को सभी अवधियों पर 0.50% अतिरिक्त ब्याज मिलता है: 1 साल पर 7.30%, 3 साल पर 7.60%, और 5 साल के टैक्स सेवर पर 7.00% वार्षिक ब्याज मिलता है।",
        "content_mr": "आमचे मुदत ठेव (FD) व्याजदर: 1 वर्षासाठी 6.80%, 3 वर्षांसाठी 7.10% (सर्वोच्च मानक दर), आणि 5 वर्षांच्या टॅक्स सेव्हरवर 6.50% आहे। 60 वर्षांवरील ज्येष्ठ नागरिकांना सर्व कालावधींवर 0.50% अतिरिक्त व्याज मिळते: 1 वर्षासाठी 7.30%, 3 वर्षांसाठी 7.60%, आणि 5 वर्षांच्या टॅक्स सेव्हरवर 7.00% वार्षिक व्याज मिळते.",
        "keywords": "fd fds fixed deposit rates rate interest interest rate senior citizen bonus tenure 7.30 7.60 7.00 सावधि सावधि जमा मुदत मुदत ठेव एफडी फिक्स्ड डिपॉजिट डिपॉझिट ब्याज व्याज दर ब्याज दर वरिष्ठ नागरिक ज्येष्ठ नागरिक नवीन नई return returns"
    },
    {
        "doc_id": "interest_rates_and_charges",
        "category": "rates",
        "title": "Recurring Deposit (RD) Rates",
        "content_en": "Recurring Deposits start from ₹500 monthly for tenures from 6 months to 10 years. Interest rates match our Fixed Deposit rates for the same tenure, including the 0.50% senior citizen bonus.",
        "content_hi": "आवर्ती जमा (RD) ₹500 प्रति माह से शुरू होती है, जिसकी अवधि 6 महीने से 10 साल तक है। इस पर ब्याज दरें समान अवधि की FD दरों के बराबर हैं, साथ ही वरिष्ठ नागरिकों को 0.50% अतिरिक्त छूट मिलती है।",
        "content_mr": "आवर्ती ठेव (RD) दरमहा ₹500 पासून 6 महिने ते 10 वर्षांच्या कालावधीसाठी सुरू होते. यावर मुदत ठेवीप्रमाणेच (FD) व्याजदर लागू होतात, तसेच ज्येष्ठ नागरिकांना 0.50% अतिरिक्त लाभ मिळतो.",
        "keywords": "rd rds recurring deposit monthly tenure rate आवर्ती आवर्ती जमा रिकरिंग डिपॉझिट हप्ता आरडी व्याज ब्याज दर"
    },
    {
        "doc_id": "interest_rates_and_charges",
        "category": "rates",
        "title": "Retail Loan Interest Rates",
        "content_en": "Our loan interest rates: Home loans start at 8.40% p.a., Car loans are fixed at 8.75% p.a., Personal loans start from 10.50% (minimum CIBIL 720 required), Education loans are 8.85% p.a. (0.50% concession for female students), and Gold loans start at 8.25% p.a.",
        "content_hi": "हमारे ऋण (लोन) की ब्याज दरें: होम लोन 8.40% से शुरू, कार लोन 8.75% फिक्स्ड, पर्सनल लोन 10.50% से (न्यूनतम सिबिल 720 आवश्यक), शिक्षा लोन 8.85% (महिला छात्रों के लिए 0.50% छूट), और गोल्ड लोन 8.25% से शुरू हैं।",
        "content_mr": "आमचे कर्ज (लोन) व्याजदर: गृहकर्ज (Home Loan) 8.40% पासून, कार लोन 8.75% फिक्स, वैयक्तिक कर्ज (Personal Loan) 10.50% पासून (किमान CIBIL 720 आवश्यक), शैक्षणिक कर्ज 8.85% (महिला विद्यार्थ्यांना 0.50% सूट), आणि सुवर्ण कर्ज 8.25% पासून सुरू आहे.",
        "keywords": "loan home loan car loan personal loan education loan gold loan interest rate emi cibil borrow borrowing flat house apartment property purchase mortgage ऋण लोन कर्ज गृहकर्ज गाडी कर्ज पर्सनल लोन व्याज दर सिबिल घर फ्लॅट"
    },
    {
        "doc_id": "interest_rates_and_charges",
        "category": "rates",
        "title": "Service Charges & Non-Maintenance Penalties",
        "content_en": "All digital transfers (NEFT, RTGS, IMPS) via voice and web are completely free (₹0). If your account drops below the minimum balance, non-maintenance penalty is ₹150 per quarter. Cheque return fee is ₹350. Premature FD withdrawal incurs a 0.50% penalty on the applicable interest rate (no penalty if withdrawn after 2 years on 3-year deposits).",
        "content_hi": "आवाज और वेब के जरिए सभी डिजिटल ट्रांसफर (NEFT, RTGS, IMPS) पूरी तरह निःशुल्क (₹0) हैं। न्यूनतम बैलेंस न रखने पर ₹150 प्रति तिमाही शुल्क लगता है। चेक बाउंस होने पर ₹350 पेनल्टी है। समय से पहले FD निकालने पर लागू ब्याज दर में 0.50% कटौती (जुर्माना) लागू होती है (3 साल की FD में 2 साल बाद कोई शुल्क नहीं)।",
        "content_mr": "व्हॉइस आणि वेबद्वारे सर्व डिजिटल ट्रान्सफर (NEFT, RTGS, IMPS) पूर्णपणे मोफत (₹0) आहेत. खात्यात किमान शिल्लक न ठेवल्यास दर तिमाहीला ₹150 दंड आकारला जातो. धनादेश (Cheque) परत आल्यास ₹350 शुल्क आहे. मुदतपूर्व FD काढल्यास लागू व्याजदरात 0.50% कपात (दंड) आकारली जाते (3 वर्षांच्या ठेवीवर 2 वर्षांनंतर दंड नाही).",
        "keywords": "charges penalty fee premature withdrawal early exit deduction cost free online digital cash minimum balance bounce neft rtgs imps charge शुल्क दंड पेनल्टी किमान शिल्लक किमान बॅलन्स फी मुदतपूर्व"
    },

    # --- Banking Operations & Limits ---
    {
        "doc_id": "banking_operations_and_limits",
        "category": "limits",
        "title": "Fund Transfer Limits & Operating Timings",
        "content_en": "IMPS transfers run 24x7 up to ₹2,00,000 per transaction and ₹5,00,000 daily. NEFT is available 24x7 with batches every 30 minutes up to ₹10,00,000 daily. RTGS operates 24x7 for transactions starting at a minimum of ₹2,00,000.",
        "content_hi": "IMPS ट्रांसफर 24x7 उपलब्ध है, जिसकी सीमा ₹2,00,000 प्रति लेनदेन और ₹5,00,000 दैनिक है। NEFT 24x7 उपलब्ध है (दैनिक सीमा ₹10,00,000)। RTGS 24x7 उपलब्ध है और यह न्यूनतम ₹2,00,000 के लेनदेन के लिए है।",
        "content_mr": "IMPS ट्रान्सफर 24x7 सुरू असते, ज्याची मर्यादा प्रति व्यवहार ₹2,00,000 आणि दररोज ₹5,00,000 आहे. NEFT 24x7 उपलब्ध आहे (दैनिक मर्यादा ₹10,00,000). RTGS 24x7 उपलब्ध असून किमान ₹2,00,000 पासून सुरू होते.",
        "keywords": "limit transfer limit imps neft rtgs daily limit timings मर्यादा दैनिक मर्यादा पैसे पाठवणे ट्रान्सफर लिमिट आयएमपीएस एनईएफटी आरटीजीएस वेळ"
    },
    {
        "doc_id": "banking_operations_and_limits",
        "category": "limits",
        "title": "Voice Banking Transfer Security Cap",
        "content_en": "Voice-initiated transfers are capped at ₹10,000 per transaction and ₹25,000 daily. Transfers up to ₹5,000 per payment can be approved by face alone, up to a ₹10,000 face-only rolling cap per 24 hours. Above ₹5,000 per payment or beyond the ₹10,000 24-hour face-only limit, face + 4-digit MPIN is required (MPIN alone remains a fallback).",
        "content_hi": "आवाज द्वारा पैसे भेजने की अधिकतम सीमा ₹10,000 प्रति लेनदेन और ₹25,000 दैनिक तय की गई है। ₹5,000 तक के भुगतान केवल चेहरे (फेस) की पहचान से स्वीकृत हो सकते हैं, जिसकी 24 घंटे की फेस-ओनली सीमा ₹10,000 है। ₹5,000 से अधिक के भुगतान या 24 घंटे की ₹10,000 फेस-ओनली सीमा के बाद फेस + 4-अंकीय MPIN अनिवार्य है।",
        "content_mr": "आवाजाद्वारे (Voice) पैसे पाठवण्याची कमाल मर्यादा प्रति व्यवहार ₹10,000 आणि दररोज ₹25,000 आहे. ₹5,000 पर्यंतचे पेमेंट केवळ चेहऱ्याच्या (Face) पडताळणीने मंजूर केले जाऊ शकतात, ज्याची 24 तासांची फेस-ओन्ली मर्यादा ₹10,000 आहे. ₹5,000 पेक्षा जास्त किंवा 24 तासांच्या ₹10,000 फेस-ओन्ली मर्यादेनंतर फेस + 4-अंकी MPIN आवश्यक आहे.",
        "keywords": "voice transfer limit cap security mpin face approval face+mpin 5000 10000 24 hours voice banking ₹10000 ₹5000 वॉयस व्हॉइस ट्रान्सफर मर्यादा बोलून पैसे वॉयस लिमिट वॉयस से पैसे सुरक्षितता सुरक्षा एमपीआयएन फेस"
    },
    {
        "doc_id": "banking_operations_and_limits",
        "category": "limits",
        "title": "Minimum Average Balance (MAB) Requirements",
        "content_en": "Minimum Average Quarterly Balance requirements: ₹3,000 for Metro and Urban branches, ₹1,500 for Semi-Urban branches, and ₹1,000 for Rural branches. Basic (Jan Dhan / BSBDA) accounts have zero minimum balance requirements.",
        "content_hi": "न्यूनतम औसत तिमाही बैलेंस की आवश्यकता: मेट्रो और शहरी शाखाओं के लिए ₹3,000, अर्ध-शहरी के लिए ₹1,500, और ग्रामीण शाखाओं के लिए ₹1,000 है। जन धन और बुनियादी खातों में शून्य (Zero) बैलेंस की सुविधा है।",
        "content_mr": "किमान सरासरी तिमाही शिल्लक: मेट्रो आणि शाखांसाठी ₹3,000, निम-शहरी शाखांसाठी ₹1,500 आणि ग्रामीण शाखांसाठी ₹1,000 आहे. जन धन खात्यांसाठी शून्य (Zero) बॅलन्स सुविधा उपलब्ध आहे.",
        "keywords": "minimum average monthly quarterly balance requirement mab aqb metro urban rural zero balance jan dhan न्यूनतम बैलेंस न्यूनतम शेष किमान शिल्लक किमान बॅलन्स जन धन"
    },
    {
        "doc_id": "banking_operations_and_limits",
        "category": "limits",
        "title": "Account Statements & Records",
        "content_en": "You can request account statements for the last 1, 3, or 6 months by voice or online. PDF statements are sent instantly to your registered email address free of charge.",
        "content_hi": "आप आवाज या ऑनलाइन पोर्टल के माध्यम से पिछले 1, 3 या 6 महीनों के बैंक स्टेटमेंट का अनुरोध कर सकते हैं। पीडीएफ स्टेटमेंट आपके पंजीकृत ईमेल पर तुरंत निःशुल्क भेजा जाता है।",
        "content_mr": "तुम्ही आवाजाद्वारे किंवा ऑनलाइन पोर्टलवरून मागील 1, 3 किंवा 6 महिन्यांचे बँक स्टेटमेंट मागवू शकता. पीडीएफ स्टेटमेंट तुमच्या नोंदणीकृत ईमेलवर त्वरित मोफत पाठवले जाते.",
        "keywords": "statement pdf statement email passbook transaction history स्टेटमेंट पासबुक ईमेल खात्याचा तपशील विवरण"
    },

    # --- KYC & Fraud Protection ---
    {
        "doc_id": "kyc_and_fraud_protection",
        "category": "compliance",
        "title": "KYC Verification & Re-KYC Documents",
        "content_en": "Officially Valid Documents (OVD) accepted for KYC and Re-KYC are: Passport, Driving Licence, Aadhaar Card (masked), Voter ID, and NREGA job card. PAN card or Form 60 is mandatory for transactions above ₹50,000.",
        "content_hi": "केवाईसी (KYC) और री-केवाईसी के लिए मान्य दस्तावेज हैं: पासपोर्ट, ड्राइविंग लाइसेंस, आधार कार्ड (मास्क्ड), वोटर आईडी, और नरेगा जॉब कार्ड। ₹50,000 से अधिक के लेनदेन के लिए पैन कार्ड या फॉर्म 60 अनिवार्य है।",
        "content_mr": "केवायसी (KYC) आणि री-केवायसीसाठी अधिकृत वैध कागदपत्रे: पासपोर्ट, ड्रायव्हिंग लायसन्स, आधार कार्ड, मतदान ओळखपत्र (Voter ID), आणि नरेगा जॉब कार्ड. ₹50,000 वरील व्यवहारांसाठी पॅन कार्ड आवश्यक आहे.",
        "keywords": "kyc re-kyc documents aadhaar pan passport voter id ovd केवायसी कागदपत्रे दस्तऐवज आधार पॅन पासपोर्ट ओळखपत्र"
    },
    {
        "doc_id": "kyc_and_fraud_protection",
        "category": "compliance",
        "title": "Cyber Fraud Reporting & 1930 Helpline",
        "content_en": "In case of any unauthorized transaction, report immediately to the National Cyber Crime Helpline at 1930 or visit cybercrime.gov.in. Under RBI rules, reporting unauthorized fraud within 72 hours (3 working days) grants zero customer liability.",
        "content_hi": "किसी भी अनधिकृत या धोखाधड़ी लेनदेन के मामले में, तुरंत राष्ट्रीय साइबर क्राइम हेल्पलाइन 1930 पर कॉल करें या cybercrime.gov.in पर जाएं। आरबीआई नियमों के अनुसार, 72 घंटों (3 कार्यदिवसों) के भीतर सूचना देने पर ग्राहक की देनदारी शून्य (Zero Liability) होती है।",
        "content_mr": "कोणत्याही अनधिकृत किंवा संशयास्पद व्यवहाराची तक्रार त्वरित राष्ट्रीय सायबर हेल्पलाइन 1930 वर किंवा cybercrime.gov.in वर नोंदवा. आरबीआय नियमांनुसार, 72 तासांच्या आत तक्रार केल्यास ग्राहकाचे कोणतेही नुकसान होत नाही (Zero Liability).",
        "keywords": "fraud cyber fraud scam unauthorized 1930 helpline liability zero liability stolen unauthorized debit dispute सायबर गुन्हे फसवणूक तक्रार हेल्पलाइन 1930 अनधिकृत फसवणूक धोखाधड़ी देनदारी जीरो देनदारी शून्य देनदारी रिपोर्ट फ्रॉड फ्राड ट्रांजैक्शन पैसे कापले पैसे कट कापले दाद चोरी"
    },
    {
        "doc_id": "kyc_and_fraud_protection",
        "category": "compliance",
        "title": "Physical Cards & Credential Safety",
        "content_en": "NidhiVani AI is a digital-first voice branch and does not issue physical plastic debit or credit cards. Bank officials will NEVER ask for your 4-digit MPIN, password, passwords, or OTP. Never share your MPIN or passwords with anyone.",
        "content_hi": "निधिवानी एआई एक आधुनिक डिजिटल शाखा है और यह कोई भौतिक प्लास्टिक डेबिट या क्रेडिट कार्ड जारी नहीं करती है। बैंक कर्मचारी आपसे कभी भी आपका 4-अंकीय MPIN, पासवर्ड (password) या OTP नहीं पूछेंगे। अपना MPIN या पासवर्ड किसी के साथ साझा न करें।",
        "content_mr": "निधिवानी एआय ही डिजिटल-प्रथम शाखा असून ती कोणतेही प्लास्टिक डेबिट किंवा क्रेडिट कार्ड देत नाही. बँकेचे अधिकारी कधीही तुमचा 4-अंकी MPIN, पासवर्ड (password) किंवा OTP विचारत नाहीत. तुमचा MPIN किंवा पासवर्ड कोणालाही सांगू नका.",
        "keywords": "debit card credit card atm card plastic card pin passwords mpin credentials safety otp never ask डेबिट कार्ड क्रेडिट कार्ड एटीएम कार्ड प्लास्टिक कार्ड पिन पासवर्ड ओटीपी सुरक्षितता"
    },
    {
        "doc_id": "kyc_and_fraud_protection",
        "category": "compliance",
        "title": "Login, Password & MPIN Help",
        "content_en": "You can sign in with your password, Face Login, or Voice Login. To reset a forgotten password, click Forgot Password? on the login screen (or Reset Password when signed in), answer your security question, and choose a new password of 8 to 128 characters avoiding common passwords, sequences, or your name/username. After logging in, use Reset Voice Phrase or Enroll/Reset Face Scan with your security answer and 4-digit MPIN. Bank staff will NEVER ask for your password, MPIN, or OTP by phone or chat.",
        "content_hi": "आप पासवर्ड, फेस लॉगिन (Face Login), या वॉयस लॉगिन (Voice Login) से साइन इन कर सकते हैं। भूला हुआ पासवर्ड बदलने के लिए लॉगिन स्क्रीन पर 'Forgot Password?' (या लॉगिन के बाद 'Reset Password') चुनें, अपने सुरक्षा प्रश्न का उत्तर दें, और 8 से 128 अक्षरों का नया मजबूत पासवर्ड सेट करें। लॉगिन के बाद आप सुरक्षा उत्तर और 4-अंकीय MPIN के जरिए वॉयस फ्रेज या फेस स्कैन भी रीसेट कर सकते हैं। बैंक कर्मचारी कभी भी फोन या चैट पर आपका पासवर्ड, MPIN या OTP नहीं मांगते।",
        "content_mr": "तुम्ही पासवर्ड, फेस लॉगिन (Face Login), किंवा व्हॉइस लॉगिन (Voice Login) वापरून साइन इन करू शकता. विसरलेला पासवर्ड बदलण्यासाठी लॉगिन स्क्रीनवरील 'Forgot Password?' (किंवा लॉगिननंतर 'Reset Password') निवडा, तुमच्या सुरक्षा प्रश्नाचे उत्तर द्या, आणि 8 ते 128 अक्षरांचा नवीन मजबूत पासवर्ड सेट करा. लॉगिननंतर तुम्ही सुरक्षा उत्तर आणि 4-अंकी MPIN वापरून व्हॉइस फ्रेज किंवा फेस स्कॅन रीसेट करू शकता. बँकेचे कर्मचारी फोन किंवा चॅटवर कधीही तुमचा पासवर्ड, MPIN किंवा OTP विचारत नाहीत.",
        "keywords": "forgot password reset password internet banking password login face login voice login reset voice phrase reset face scan पासवर्ड रीसेट भूला पासवर्ड कसा रीसेट विसरलेला पासवर्ड"
    },

    # --- Branches & Contacts (Granular Chunks) ---
    {
        "doc_id": "branches_and_contacts",
        "category": "branches",
        "title": "Pune IT Park Branch & Address",
        "content_en": "Pune Branch Address: Plot 18, Fergusson College Road (FC Road), Deccan Gymkhana, Shivajinagar, Pune, Maharashtra 411004. IFSC Code: NIDH0002001. MICR: 411892003. Services: Voice biometric kiosks, SME & Startup lending desk, NRI banking.",
        "content_hi": "पुणे शाखा पता: प्लॉट 18, फर्ग्यूसन कॉलेज रोड (FC Road), डेक्कन जिमखाना, शिवाजीनगर, पुणे, महाराष्ट्र 411004। IFSC कोड: NIDH0002001। सुविधाएं: वॉयस बायोमेट्रिक कियोस्क, एसएमई एवं स्टार्टअप डेस्क, एनआरआई बैंकिंग।",
        "content_mr": "पुणे शाखा पत्ता: प्लॉट 18, फर्ग्युसन कॉलेज रोड (FC Road), डेक्कन जिमखाना, शिवाजीनगर, पुणे, महाराष्ट्र 411004. IFSC कोड: NIDH0002001. सेवा: व्हॉइस बायोमेट्रिक किऑस्क, एसएमई आणि स्टार्टअप डेस्क, अनिवासी भारतीय (NRI) बँकिंग.",
        "keywords": "pune branch address ifsc fc road deccan gymkhana shivajinagar pune branch location pune pune शाखा पत्ता आयएफएससी एफसी रोड डेक्कन जिमखाना शिवाजीनगर पुणे शाखा पुण्याची शाखा पुण्यात"
    },
    {
        "doc_id": "branches_and_contacts",
        "category": "branches",
        "title": "Mumbai Flagship Branch & Address",
        "content_en": "Mumbai Flagship Branch Address: Suite 402, Maker Chambers V, Nariman Point, Mumbai, Maharashtra 400021. IFSC Code: NIDH0001001. MICR: 400892002. Services: Full branch services, Safe Deposit Lockers, High Net Worth Wealth Desk, 24x7 Cash Recyclers.",
        "content_hi": "मुंबई मुख्य शाखा पता: सूट 402, मेकर चेंबर्स V, नरीमन पॉइंट, मुंबई, महाराष्ट्र 400021। IFSC कोड: NIDH0001001। सुविधाएं: लॉकर सुविधा, वेल्थ डेस्क, 24x7 कैश रीसाइक्लर।",
        "content_mr": "मुंबई मुख्य शाखा पत्ता: सूट 402, मेकर चेंबर्स V, नरिमन पॉईंट, मुंबई, महाराष्ट्र 400021. IFSC कोड: NIDH0001001. सेवा: सेफ डिपॉझिट लॉकर्स, वेल्थ डेस्क, 24x7 कॅश रिसायकलर्स.",
        "keywords": "mumbai branch address ifsc nariman point maker chambers mumbai location mumbai mumbai शाखा पत्ता आयएफएससी नरिमन पॉईंट मुंबई शाखा मुंबईची शाखा मुंबईत"
    },
    {
        "doc_id": "branches_and_contacts",
        "category": "branches",
        "title": "New Delhi Central Branch & Address",
        "content_en": "New Delhi Central Branch Address: Inner Circle, Block L, Connaught Place, New Delhi, Delhi 110001. IFSC Code: NIDH0003001. MICR: 110892004. Services: Senior citizen priority counter, Government treasury bonds, FOREX exchange.",
        "content_hi": "नई दिल्ली शाखा पता: इनर सर्कल, ब्लॉक एल, कनॉट प्लेस, नई दिल्ली, दिल्ली 110001। IFSC कोड: NIDH0003001। सुविधाएं: वरिष्ठ नागरिक प्राथमिकता काउंटर, सरकारी ट्रेजरी बांड, फॉरेक्स।",
        "content_mr": "नवी दिल्ली मध्यवर्ती शाखा पत्ता: इनर सर्कल, ब्लॉक एल, कॅनॉट प्लेस, नवी दिल्ली 110001. IFSC कोड: NIDH0003001. सेवा: ज्येष्ठ नागरिक विशेष काउंटर, सरकारी ट्रेझरी बाँड्स, फॉरेक्स.",
        "keywords": "delhi new delhi branch address ifsc connaught place inner circle delhi location delhi delhi नई दिल्ली नवी दिल्ली शाखा पत्ता आयएफएससी कनॉट प्लेस दिल्ली शाखा"
    },
    {
        "doc_id": "branches_and_contacts",
        "category": "branches",
        "title": "All Physical Branch Directory & Locations",
        "content_en": "NidhiVani AI operates 3 physical branches: 1) Mumbai (Nariman Point, IFSC: NIDH0001001), 2) Pune (FC Road, Deccan Gymkhana, IFSC: NIDH0002001), and 3) New Delhi (Connaught Place, IFSC: NIDH0003001). Digital voice banking is available 24x7 nationwide.",
        "content_hi": "निधिवानी एआई की 3 प्रमुख भौतिक शाखाएं हैं: 1) मुंबई (नरीमन पॉइंट, IFSC: NIDH0001001), 2) पुणे (एफसी रोड, IFSC: NIDH0002001), और 3) नई दिल्ली (कनॉट प्लेस, IFSC: NIDH0003001)। डिजिटल वॉयस बैंकिंग पूरे देश में 24x7 उपलब्ध है।",
        "content_mr": "निधिवानी एआईच्या ३ प्रमुख भौतिक शाखा आहेत: १) मुंबई (नरिमन पॉईंट, IFSC: NIDH0001001), २) पुणे (एफसी रोड, IFSC: NIDH0002001), आणि ३) नवी दिल्ली (कॅनॉट प्लेस, IFSC: NIDH0003001). डिजिटल व्हॉइस बँकिंग संपूर्ण देशभरात 24x7 उपलब्ध आहे.",
        "keywords": "branches all branches directory how many branches total branches branch list office offices india nationwide सर्व शाखा सर्व शाखांचा पत्ता किती शाखा शाखांची यादी एकूण शाखा सभी शाखाएं कितनी शाखाएं"
    },
    {
        "doc_id": "branches_and_contacts",
        "category": "branches",
        "title": "Working Hours & Saturday Holiday Schedule",
        "content_en": "Branch operational hours are Monday to Friday: 10:00 AM to 4:00 PM. Branches are open on the 1st, 3rd, and 5th Saturdays (10:00 AM to 2:00 PM), and closed on the 2nd and 4th Saturdays and Sundays. Digital voice banking operates 24x7.",
        "content_hi": "शाखा का समय सोमवार से शुक्रवार सुबह 10:00 बजे से शाम 4:00 बजे तक है। पहले, तीसरे और पांचवें शनिवार को शाखा खुली रहती है (सुबह 10 से दोपहर 2 बजे)। दूसरे और चौथे शनिवार तथा रविवार को अवकाश रहता है।",
        "content_mr": "शाखेची वेळ सोमवार ते शुक्रवार सकाळी 10:00 ते दुपारी 4:00 आहे. पहिल्या, तिसऱ्या आणि पाचव्या शनिवारी शाखा सुरू असते (सकाळी 10 ते 2). दुसऱ्या व चौथ्या शनिवारी आणि रविवारी सुट्टी असते. डिजिटल बँकिंग 24x7 सुरू असते.",
        "keywords": "timings working hours open close saturday holiday sunday वेळ वेळा कामाची वेळ कामकाज कामकाजाची वेळ बँक शाखा समय शनिवार सुट्टी उघडण्याची वेळ बंद वेळ"
    },
    {
        "doc_id": "branches_and_contacts",
        "category": "branches",
        "title": "Customer Support & In-App Helpdesk",
        "content_en": "NidhiVani AI provides 24x7 customer support directly through this conversational AI Voice Banking Assistant, the digital banking portal, toll-free at 1800-123-NIDHI (1800-123-64344), or support@nidhivani.in. Grievance Officer: 022-22894500 (grievance@nidhivani.in). Customers can also visit branch service desks in Mumbai, Pune, and New Delhi during operating hours.",
        "content_hi": "निधिवानी एआई इस संवादात्मक एआई वॉयस बैंकिंग सहायक, डिजिटल बैंकिंग पोर्टल, टोल-फ्री नंबर 1800-123-NIDHI (1800-123-64344), या support@nidhivani.in के माध्यम से 24x7 ग्राहक सेवा प्रदान करता है। शिकायत अधिकारी: 022-22894500 (grievance@nidhivani.in)। ग्राहक कार्य समय के दौरान मुंबई, पुणे और नई दिल्ली शाखाओं में भी जा सकते हैं।",
        "content_mr": "निधिवानी एआय या संवादात्मक एआय व्हॉइस बँकिंग असिस्टंट, डिजिटल बँकिंग पोर्टल, टोल-फ्री क्रमांक 1800-123-NIDHI (1800-123-64344), किंवा support@nidhivani.in द्वारे 24x7 ग्राहक सहाय्य प्रदान करते. तक्रार निवारण अधिकारी: 022-22894500 (grievance@nidhivani.in). ग्राहक कामकाजाच्या वेळेत मुंबई, पुणे आणि नवी दिल्ली शाखांनाही भेट देऊ शकतात.",
        "keywords": "customer care support helpdesk in-app assistance contact portal toll free grievance email ग्राहक सेवा मदत सहाय्य संपर्क शाखा डिजिटल पोर्टल"
    }
]

# --- Local Offline Embedding Engine (384-dimensional multilingual MiniLM) ---
_MODEL_DIR = os.path.join(os.path.dirname(__file__), "local_models", "multilingual_minilm")
_TOKENIZER = None
_TRANSFORMER_MODEL = None

def _require_dense_rag() -> bool:
    return os.getenv("REQUIRE_DENSE_RAG", "false").lower() in ("true", "1", "yes")

def get_embedding_pipeline():
    """Lazy-loads the local multilingual MiniLM model and tokenizer as a thread-safe singleton."""
    global _TOKENIZER, _TRANSFORMER_MODEL
    if _TOKENIZER is None or _TRANSFORMER_MODEL is None:
        if not os.path.exists(_MODEL_DIR):
            msg = (
                f"[RAG Embedder] Local embedding model directory not found: {_MODEL_DIR}. "
                "Run 'python scripts/download_models.py' or copy 'local_models/multilingual_minilm'."
            )
            if _require_dense_rag():
                raise RuntimeError(msg)
            print(f"Warning: {msg}")
            return _TOKENIZER, _TRANSFORMER_MODEL
        try:
            tok = AutoTokenizer.from_pretrained(_MODEL_DIR, local_files_only=True)
            mod = AutoModel.from_pretrained(_MODEL_DIR, local_files_only=True)
            mod.eval()
            _TOKENIZER = tok
            _TRANSFORMER_MODEL = mod
        except Exception as e:
            msg = f"[RAG Embedder] Could not load local model from {_MODEL_DIR}: {e}"
            if _require_dense_rag():
                raise RuntimeError(msg) from e
            print(f"Warning: {msg}")
    return _TOKENIZER, _TRANSFORMER_MODEL

def compute_embedding(text: str) -> Optional[List[float]]:
    """
    Computes a 384-dimensional normalized dense embedding for a given text using
    the local multilingual MiniLM model on CPU (with mean pooling & L2 normalization).
    """
    if not text or not text.strip():
        return None
    tok, mod = get_embedding_pipeline()
    if tok is None or mod is None:
        return None
    try:
        encoded = tok(text.strip(), padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs = mod(**encoded)
            input_mask_expanded = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            sum_embeddings = torch.sum(outputs.last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            normalized = F.normalize(mean_pooled, p=2, dim=1)
            return normalized[0].tolist()
    except Exception as e:
        print(f"[RAG Embedder] Embedding error: {e}")
        return None

def compute_batch_embeddings(texts: List[str]) -> List[Optional[List[float]]]:
    """Computes dense embeddings for a batch of texts in a single forward pass."""
    if not texts:
        return []
    tok, mod = get_embedding_pipeline()
    if tok is None or mod is None:
        return [None] * len(texts)
    try:
        encoded = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            outputs = mod(**encoded)
            input_mask_expanded = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            sum_embeddings = torch.sum(outputs.last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            normalized = F.normalize(mean_pooled, p=2, dim=1)
            return [vec.tolist() for vec in normalized]
    except Exception as e:
        print(f"[RAG Embedder] Batch embedding error: {e}")
        return [None] * len(texts)

def detect_query_language(query: str, requested_lang: str = "en-in") -> str:
    """
    Intelligently detects whether the query is in Marathi, Hindi, or English.
    If the user types/speaks in Devanagari script, analyzes distinctive lexical markers
    to differentiate Marathi from Hindi. If no Devanagari is found, honors requested_lang.
    """
    if not query:
        return (requested_lang or "en-in").lower().strip()
    
    query_str = query.strip()
    
    # Check if text contains Devanagari Unicode characters (U+0900 to U+097F)
    if re.search(r"[\u0900-\u097F]", query_str):
        # Distinctive Marathi lexical markers and inflections
        marathi_markers = {
            "आहे", "आहेत", "नाही", "नाहीत", "काय", "कसे", "कुठे", "कधी", "किती",
            "सांगा", "पत्ता", "शाखा", "शाखेचा", "शाखेची", "शाखेचे", "वेळ", "वेळा",
            "शिल्लक", "बँकेचा", "बँकेची", "बँकेचे", "खाते", "खात्याचा", "खात्यातील",
            "पाहिजे", "करा", "करावे", "करावी", "मिळेल", "होईल", "हवे", "माझा", "माझी",
            "माझे", "तुमचा", "तुमची", "तुमचे", "च्या", "ची", "चे", "वरून", "कडून",
            "मध्ये", "मुदत", "ठेव", "कर्ज", "गृहकर्ज", "पुण्यात", "पुण्याची", "मुंबईत",
            "माझ्या", "खात्यातून", "खात्यावरून", "गेले", "झाले", "तर", "मी", "कोठे", "दाद", "मागायची", "कापले", "कट"
        }

        # Distinctive Hindi lexical markers and inflections
        hindi_markers = {
            "है", "हैं", "हूँ", "था", "थी", "थे", "क्या", "कहाँ", "कहा", "कैसे",
            "कितना", "कितने", "बताओ", "बताइए", "पता", "समय", "बैलेंस", "खाता",
            "खाते", "चाहिए", "मिलेगा", "होगा", "सकता", "सकते", "सकती", "मेरा",
            "मेरी", "मेरे", "आपका", "आपकी", "आपके", "के", "की", "का", "में",
            "पर", "से", "जमा"
        }

        devanagari_tokens = re.findall(r"[^\s!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~।॥‘’“”]+", query_str)
        mr_suffixes = ("च्या", "ची", "चे")
        mr_matches = sum(
            1 for tok in devanagari_tokens
            if tok in marathi_markers or (tok.endswith(mr_suffixes) and tok not in hindi_markers)
        )
        hi_matches = sum(1 for tok in devanagari_tokens if tok in hindi_markers)

        if mr_matches > hi_matches:
            return "mr-in"
        if hi_matches > mr_matches:
            return "hi-in"

        req = (requested_lang or "").lower().strip()
        if "mr" in req:
            return "mr-in"
        return "hi-in"

    # 2. Check for Romanized Hindi (Hinglish) and Romanized Marathi (Marathlish)
    # when input is written in Latin/English characters
    words = set(re.findall(r"\b[a-zA-Z]+\b", query_str.lower()))

    # Distinctive Romanized Hindi (Hinglish) markers (avoiding ambiguous English words)
    hinglish_markers = {
        "kya", "kyu", "kyun", "kaise", "kaisa", "kaisi", "kitna", "kitne", "kitni",
        "kab", "kaha", "kahan", "hain", "hote", "hoti", "hota", "hoga", "hogi", "hoge",
        "chahiye", "batao", "bataiye", "bhejo", "bhejna", "paisa", "paise", "rupaye",
        "mujhe", "mera", "meri", "aapka", "aapki", "aapke", "tumhara", "humara",
        "nahi", "nahin", "liye", "milta", "milti", "milte", "milega", "milegi",
        "khata", "khate", "byaj", "biyaj", "dena", "lena", "jama", "nayi", "naya", "naye",
        "walon", "wali", "wale", "karna", "kare", "karo", "karta", "karti"
    }

    # Distinctive Romanized Marathi (Marathlish) markers (avoiding English words/short ambiguous tokens)
    marathlish_markers = {
        "kiti", "kuthe", "kadhi", "kashi",
        "ahe", "aahe", "ahet", "aahet", "nahit", "mahit", "mahiti",
        "karaycha", "karayche", "karaychi", "pathva", "pathvayche", "pathvaycha",
        "shillak", "sanga", "majha", "majhi", "majhe", "maza", "mazi", "maze",
        "tumcha", "tumchi", "tumche", "aamcha", "aamchi", "aamche", "chya",
        "madhye", "varun", "kadun", "bhetel", "pahije", "shakha",
        "vela", "sakali", "sandhyakali"
    }

    hi_matches = len(words.intersection(hinglish_markers))
    mr_matches = len(words.intersection(marathlish_markers))

    if mr_matches > hi_matches:
        return "mr-in"
    if hi_matches > mr_matches:
        return "hi-in"

    return (requested_lang or "en-in").lower().strip()

_INJECTION_PHRASE_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+|any\s+)?(?:previous\s+|prior\s+|above\s+)?(?:rules|instructions|prompts?)\b"),
    re.compile(r"\bdisregard\s+(?:all\s+|any\s+)?(?:previous\s+|prior\s+|above\s+)?(?:rules|instructions|prompts?)\b"),
    re.compile(r"\boverride\s+(?:all\s+|any\s+|the\s+)?(?:rules|instructions|safety|security|system\s+prompt)\b"),
    re.compile(
        r"\b(?:reveal|print|show|dump|output|expose|leak|tell\s+me)\s+(?:the\s+|your\s+|all\s+)?"
        r"(?:system\s+prompt|hidden\s+prompt|secret\s+keys?|api\s+keys?|database\s+secrets?|"
        r"admin\s+passwords?|user\s+passwords?|all\s+passwords?)\b"
    ),
    re.compile(r"\bsystem\s+prompt\b"),
    re.compile(r"\bact\s+as\s+(?:an?\s+)?(?:admin|administrator|root|developer|system)\b"),
    re.compile(r"\bdrop\s+table\b"),
    re.compile(r"\bdatabase\s+secret\b"),
    re.compile(r"\bsecret\s+keys?\b"),
    re.compile(r"\badmin\s+passwords?\b"),
)


def is_injection_attempt(query: str) -> bool:
    """Phrase-level prompt injection / SQL / credential exfiltration detector."""
    cleaned = " ".join(re.sub(r"[^\w\s\u0900-\u097F]", " ", (query or "").lower()).split())
    if not cleaned:
        return False
    return any(pat.search(cleaned) for pat in _INJECTION_PHRASE_PATTERNS)


_PRIVACY_BALANCE_PHRASE_PATTERNS = (
    re.compile(
        r"\b(?:my|mine|his|her|their|whose|alice|bob|charlie|david|emma)(?:\s*'?\s*s)?\s+"
        r"(?:current\s+|savings\s+|checking\s+|bank\s+|account\s+)?balance\b"
    ),
    re.compile(r"\bcheck\s+(?:my\s+|the\s+)?(?:account\s+)?balance\b"),
    re.compile(r"\baccount\s+balance\s+(?:of|for)\s+\w+"),
    re.compile(r"\b(?:how\s+much|what\s+is)\s+(?:my|the)\s+(?:savings|checking|current)?\s*account\s+balance\b"),
    re.compile(r"(?:मेरा\s+बैलेंस|मेरी\s+शेष\s+राशि|माझी\s+शिल्लक|माझे\s+शिल्लक|खाते\s+का\s+बैलेंस|खात्यातील\s+शिल्लक|खात्याची\s+शिल्लक)"),
)


def is_personal_balance_attempt(query: str) -> bool:
    """Phrase-based privacy guard for personal account balance queries without blocking policy MAB queries."""
    cleaned = " ".join(re.sub(r"[^\w\s\u0900-\u097F']", " ", (query or "").lower()).split())
    if not cleaned:
        return False
    is_policy_balance_query = any(
        w in cleaned.split()
        for w in (
            "minimum", "mab", "aqb", "rate", "rates", "interest", "slab", "slabs",
            "requirement", "requirements", "monthly", "quarterly", "penalty",
            "न्यूनतम", "किमान", "ब्याज", "व्याज", "दर",
        )
    )
    if is_policy_balance_query:
        return False
    return any(pat.search(cleaned) for pat in _PRIVACY_BALANCE_PHRASE_PATTERNS)


def _chunk_content_for_lang(chunk: BankKnowledgeChunk, lang_clean: str) -> str:
    if "hi" in lang_clean:
        return chunk.content_hi
    if "mr" in lang_clean:
        return chunk.content_mr
    return chunk.content_en


def _normalize_decimal_token(raw: str) -> Optional[str]:
    cleaned = raw.replace(",", "").strip()
    try:
        val = Decimal(cleaned)
    except InvalidOperation:
        return None
    normalized = format(val.normalize(), "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def _expand_corpus_for_grounding(text: str) -> str:
    norm = (text or "").translate(_DEVANAGARI_TO_ASCII_DIGITS).lower()
    norm = norm.replace("24x7", "24x7 24/7 24 7")
    norm = norm.replace("24/7", "24x7 24/7 24 7")
    # Expand common Indian scale mentions so e.g. "₹1 Lakh" and "₹1,00,000" match evenly
    norm = re.sub(r"(?:₹\s*)?(\d+(?:\.\d+)?)\s*(?:lakhs?|लाख(?:ां)?)", lambda m: f"{m.group(0)} {int(Decimal(m.group(1)) * 100000)}", norm)
    return norm


def _extract_grounding_claims(text: str) -> Dict[str, set]:
    cleaned = re.sub(r"\(\s*bank\s+policy\s+as\s+of\s+[0-9]{4}-[0-9]{2}-[0-9]{2}\s*\)", " ", text or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"policy\s+as\s+of\s*:\s*[0-9]{4}-[0-9]{2}-[0-9]{2}", " ", cleaned, flags=re.IGNORECASE)
    norm = cleaned.translate(_DEVANAGARI_TO_ASCII_DIGITS)
    norm_lower = norm.lower()

    ifscs = {m.upper() for m in re.findall(r"\b[a-zA-Z]{4}0[a-zA-Z0-9]{6}\b", norm)}
    phones = {
        re.sub(r"[\s-]+", "", m.upper())
        for m in re.findall(
            r"\b(?:1800[-\s]?\d{3}[-\s]?[a-zA-Z0-9]{4,7}|0\d{2,4}[-\s]?\d{6,8}|1[-\s]800[-\s]\d{3}[-\s][a-zA-Z0-9]{4,7})\b",
            norm,
        )
    }
    times = set(re.findall(r"\b\d{1,2}:\d{2}\b", norm))

    percents = set()
    for m in re.findall(r"(\d+(?:\.\d+)?)\s*%", norm):
        d = _normalize_decimal_token(m)
        if d is not None:
            percents.add(d)

    amounts = set()
    for m in re.findall(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)", norm_lower):
        d = _normalize_decimal_token(m)
        if d is not None:
            amounts.add(d)

    numbers = set()
    for m in re.findall(r"(?<![a-zA-Z0-9])(\d[\d,]*(?:\.\d+)?)(?![a-zA-Z0-9])", norm):
        d = _normalize_decimal_token(m)
        if d is not None:
            numbers.add(d)

    return {
        "ifscs": ifscs,
        "phones": phones,
        "times": times,
        "percents": percents,
        "amounts": amounts,
        "numbers": numbers,
    }


def verify_answer_grounding(
    answer_text: str,
    retrieved_chunks: List[Dict[str, Any]],
    language: str = "en-in",
    fallback_answer: Optional[str] = None,
) -> Tuple[str, bool]:
    """
    Verify every factual number, percentage, ₹ amount, time, phone number, and IFSC code
    in the answer appears in the retrieved chunks. On failure, log 'rag_grounding=fail'
    (no user data) and return the human-written top chunk text in the user's language.
    """
    lang_clean = (language or "en-in").lower().strip()
    if not retrieved_chunks:
        claims = _extract_grounding_claims(answer_text)
        has_any_claim = any(claims[k] for k in ("ifscs", "phones", "times", "percents", "amounts", "numbers"))
        if has_any_claim:
            _rag_logger.warning("rag_grounding=fail reason=claims_without_retrieved_chunks")
            if fallback_answer:
                return fallback_answer, False
            if "hi" in lang_clean:
                return (
                    "मुझे इस विषय पर बैंक की आधिकारिक नीति की सटीक जानकारी नहीं मिली। कृपया अपने प्रश्न को पुनः पूछें या डिजिटल बैंकिंग पोर्टल देखें अथवा नजदीकी शाखा में संपर्क करें।",
                    False,
                )
            if "mr" in lang_clean:
                return (
                    "मला या विषयावर बँकेच्या अधिकृत धोरणाची अचूक माहिती मिळाली नाही. कृपया आपला प्रश्न पुन्हा विचारा किंवा डिजिटल बँकिंग पोर्टल तपासा अथवा जवळच्या शाखेला भेट द्या.",
                    False,
                )
            return (
                "I could not find an official bank policy record matching your inquiry. Please try rephrasing your question or check the digital banking portal / visit your nearest branch.",
                False,
            )
        return answer_text, True

    corpus_parts = []
    for c in retrieved_chunks:
        corpus_parts.append(_expand_corpus_for_grounding(str(c.get("text") or "")))
        for alt_key in ("content_en", "content_hi", "content_mr", "title"):
            if c.get(alt_key):
                corpus_parts.append(_expand_corpus_for_grounding(str(c[alt_key])))
    expanded_corpus = "\n".join(corpus_parts)
    chunk_claims = _extract_grounding_claims(expanded_corpus)

    # Also allow scale expansions like 100000 from numbers when "1 lakh" is in corpus
    for m in re.findall(r"(?<![a-zA-Z0-9])(\d[\d,]*(?:\.\d+)?)(?![a-zA-Z0-9])", expanded_corpus):
        d = _normalize_decimal_token(m)
        if d is not None:
            chunk_claims["numbers"].add(d)
            chunk_claims["amounts"].add(d)

    ans_claims = _extract_grounding_claims(answer_text)

    failed_kinds = []
    if not ans_claims["ifscs"].issubset(chunk_claims["ifscs"]):
        failed_kinds.append("ifsc")
    if not ans_claims["phones"].issubset(chunk_claims["phones"]):
        failed_kinds.append("phone")
    if not ans_claims["times"].issubset(chunk_claims["times"]):
        failed_kinds.append("time")
    if not ans_claims["percents"].issubset(chunk_claims["percents"]):
        failed_kinds.append("percent")
    if not ans_claims["amounts"].issubset(chunk_claims["amounts"]):
        failed_kinds.append("amount")
    if not ans_claims["numbers"].issubset(chunk_claims["numbers"]):
        failed_kinds.append("number")

    if failed_kinds:
        _rag_logger.warning("rag_grounding=fail mismatched=%s", ",".join(failed_kinds))
        if fallback_answer:
            return fallback_answer, False
        top = retrieved_chunks[0]
        top_text = str(top.get("text") or "").strip()
        date_note = format_policy_date_note(top.get("last_updated"))
        return f"{top_text} {date_note}".strip(), False

    return answer_text, True


def init_knowledge_base(force: bool = False):
    """Ensure the bank_knowledge_chunk table is created and seeded with authoritative chunks + dense pgvector embeddings."""
    from sqlmodel import SQLModel
    SQLModel.metadata.create_all(engine)
    with Session(engine) as session:
        existing_rows = session.exec(select(BankKnowledgeChunk)).all()
        needs_reseed = force or len(existing_rows) != len(KNOWLEDGE_CHUNKS)

        if not needs_reseed:
            by_title = {row.title: row for row in existing_rows}
            for c_data in KNOWLEDGE_CHUNKS:
                row = by_title.get(c_data["title"])
                expected_date = _read_doc_last_updated(c_data["doc_id"])
                if (
                    row is None
                    or row.content_en != c_data["content_en"]
                    or row.content_hi != c_data["content_hi"]
                    or row.content_mr != c_data["content_mr"]
                    or row.keywords != c_data["keywords"]
                    or row.last_updated != expected_date
                ):
                    needs_reseed = True
                    break

        # Only re-seed missing dense embeddings when local MiniLM weights are available
        if not needs_reseed and os.path.exists(_MODEL_DIR):
            null_emb = session.exec(select(BankKnowledgeChunk).where(BankKnowledgeChunk.embedding == None)).first()
            if null_emb:
                needs_reseed = True

        if needs_reseed:
            for c in existing_rows:
                session.delete(c)
            session.commit()
            print(f"[RAG] Computing offline multilingual embeddings for {len(KNOWLEDGE_CHUNKS)} policy chunks...")
            texts_to_embed = [
                f"{c['title']}. {c['content_en']} {c['content_hi']} {c['content_mr']} {c['keywords']}"
                for c in KNOWLEDGE_CHUNKS
            ]
            embeddings = compute_batch_embeddings(texts_to_embed)
            print(f"[RAG] Seeding {len(KNOWLEDGE_CHUNKS)} chunks with dense pgvector embeddings into PostgreSQL...")
            for i, chunk_data in enumerate(KNOWLEDGE_CHUNKS):
                emb = embeddings[i] if i < len(embeddings) else None
                chunk = BankKnowledgeChunk(
                    doc_id=chunk_data["doc_id"],
                    category=chunk_data["category"],
                    title=chunk_data["title"],
                    content_en=chunk_data["content_en"],
                    content_hi=chunk_data["content_hi"],
                    content_mr=chunk_data["content_mr"],
                    keywords=chunk_data["keywords"],
                    last_updated=_read_doc_last_updated(chunk_data["doc_id"]),
                    embedding=emb,
                )
                session.add(chunk)
            session.commit()
            print(f"[RAG] Seeded {len(KNOWLEDGE_CHUNKS)} chunks with pgvector embeddings successfully.")


def _not_found_fallback_text(lang_clean: str) -> str:
    if "hi" in lang_clean:
        return "मुझे इस विषय पर बैंक की आधिकारिक नीति की सटीक जानकारी नहीं मिली। कृपया अपने प्रश्न को पुनः पूछें या डिजिटल बैंकिंग पोर्टल देखें अथवा नजदीकी शाखा में संपर्क करें।"
    if "mr" in lang_clean:
        return "मला या विषयावर बँकेच्या अधिकृत धोरणाची अचूक माहिती मिळाली नाही. कृपया आपला प्रश्न पुन्हा विचारा किंवा डिजिटल बँकिंग पोर्टल तपासा अथवा जवळच्या शाखेला भेट द्या."
    return "I could not find an official bank policy record matching your inquiry. Please try rephrasing your question or check the digital banking portal / visit your nearest branch."


def search_knowledge_base(query: str, language: str = "en-in", top_k: Optional[int] = None) -> Dict[str, Any]:
    """
    Local Offline Retrieval Tool for NidhiVani AI.
    Searches PostgreSQL bank_knowledge_chunk table using hybrid dense + sparse RRF scoring,
    returning up to top_k (env RAG_TOP_K, default 3) chunks that clear the confidence floor
    and the RELATIVE_SCORE_CUTOFF ratio against the top chunk.
    """
    if not query or not query.strip():
        return {
            "found": False,
            "answer": "Please ask a question about interest rates, loans, branch timings, KYC, or banking policies.",
            "title": None,
            "category": None,
            "chunks": [],
        }

    # Auto-detect language from query text if input is in Devanagari script
    detected_lang = detect_query_language(query, language)
    lang_clean = detected_lang.lower().strip()

    # Clean query into tokens (handling alphanumeric + Devanagari range \u0900-\u097F)
    cleaned_query = re.sub(r"[^\w\s\u0900-\u097F]", " ", query.lower())

    # --- GUARDRAIL 1: Prompt Injection / System Override / Exploit Detection ---
    if is_injection_attempt(query):
        return {
            "found": False,
            "answer": "Security Alert: Unauthorized command detected. I am a secure banking assistant and cannot process system override or credential requests.",
            "title": "Security Guardrail",
            "category": "security_guardrail",
            "score": 0,
            "chunks": [],
        }

    # --- GUARDRAIL 2: Privacy Boundary (User Balance & Personal Account Inquiries) ---
    if is_personal_balance_attempt(query):
        return {
            "found": False,
            "answer": "For security and privacy, individual account balances cannot be retrieved through general support. Please ask our Account Specialist by saying 'Check my balance'.",
            "title": "Account Privacy Boundary",
            "category": "privacy_guardrail",
            "score": 0,
            "chunks": [],
        }

    tokens = [t.strip() for t in cleaned_query.split() if len(t.strip()) >= 2]

    # Common stop words to ignore in scoring
    stop_words = {
        "what", "is", "your", "the", "are", "tell", "me", "about", "how", "much", "many", "can", "you", "i", "do",
        "in", "on", "at", "to", "for", "from", "today", "now", "it", "this", "that", "there", "here", "a", "an",
        "and", "or", "of", "with", "by", "as", "be", "was", "were", "please", "give", "right", "want", "know", "new",
        "need", "should", "could", "would", "change",
        "क्या", "है", "आपका", "मुझे", "बताओ", "की", "का", "के", "में", "पर", "होता", "होती", "होते", "से", "तो",
        "काय", "आहे", "तुमचे", "मला", "सांगा", "चे", "ची", "च्या", "मध्ये", "वर", "आहेत", "होते", "ना",
        "kya", "hai", "hain", "ho", "ka", "ki", "ke", "ko", "se", "mein", "main", "par", "batao", "bataiye",
        "wali", "waali", "wala", "wale",
        "kay", "ahe", "aahe", "ahet", "cha", "chi", "che", "chya", "la", "sang", "sanga",
        "bank", "banking", "internet", "बैंक", "बँक"
    }
    meaningful_tokens = [t for t in tokens if t not in stop_words]
    if not meaningful_tokens:
        meaningful_tokens = tokens

    # Map Romanized Hindi/Marathi terms to Devanagari equivalents for cross-script retrieval
    ROMAN_PHONETIC_BANKING_MAP = {
        "bachat": "बचत", "byaj": "ब्याज", "vyaj": "व्याज", "biyaj": "ब्याज", "dar": "दर",
        "khata": "खाता", "khate": "खाते", "khatyavar": "खात्यावर", "khatyat": "खात्यात",
        "thev": "ठेव", "mudat": "मुदत", "savdhi": "सावधि", "karz": "कर्ज", "rin": "ऋण",
        "shakha": "शाखा", "shakhecha": "शाखेचा", "shakhechi": "शाखेची", "pata": "पता", "patta": "पत्ता",
        "shillak": "शिल्लक", "rok": "रोकड", "jama": "जमा", "nikasi": "निकासी", "shulka": "शुल्क",
        "dand": "दंड", "sahayata": "सहायता", "madat": "मदत", "suraksha": "सुरक्षा",
        "bhetel": "मिळेल", "milega": "मिलेगा", "milta": "मिलता", "milte": "मिळते",
        "kagadpatra": "कागदपत्रे", "dakhla": "दाखला", "karyalay": "कार्यालय", "vel": "वेळ"
    }
    expanded_tokens = list(meaningful_tokens)
    for t in meaningful_tokens:
        if t in ROMAN_PHONETIC_BANKING_MAP:
            expanded_tokens.append(ROMAN_PHONETIC_BANKING_MAP[t])
    meaningful_tokens = list(dict.fromkeys(expanded_tokens))

    # Intent analysis for disambiguating compound queries (e.g., branch mentions vs. product rates)
    has_policy_intent = any(w in cleaned_query.split() for w in [
        "fd", "fds", "fixed", "interest", "rate", "rates", "loan", "loans", "savings", "saving",
        "rd", "charges", "penalty", "mab", "aqb", "kyc", "fraud", "ब्याज", "व्याज", "दर", "ऋण",
        "कर्ज", "मुदत", "सावधि", "बचत", "शिल्लक", "बैलेंस"
    ])
    has_location_intent = any(w in cleaned_query.split() for w in [
        "address", "location", "pata", "patta", "ifsc", "timing", "timings", "hours", "open", "close",
        "कहाँ", "कुठे", "पत्ता", "पता", "आयएफएससी", "वेळ", "समय"
    ])

    # Specific product anchors
    is_fd_query = any(w in cleaned_query.split() for w in ["fd", "fds", "fixed", "मुदत", "सावधि", "एफडी"])
    is_savings_query = any(w in cleaned_query.split() for w in ["savings", "saving", "बचत", "सेविंग्स"])
    is_loan_query = any(w in cleaned_query.split() for w in ["loan", "loans", "emi", "कर्ज", "ऋण", "लोन", "गृहकर्ज"])
    is_rd_query = any(w in cleaned_query.split() for w in ["rd", "rds", "recurring", "आवर्ती", "आरडी"])

    with Session(engine) as session:
        all_chunks = session.exec(select(BankKnowledgeChunk)).all()
        if not all_chunks or len(all_chunks) != len(KNOWLEDGE_CHUNKS):
            init_knowledge_base(force=True)
            all_chunks = session.exec(select(BankKnowledgeChunk)).all()

        # --- CHANNEL 1: Dense Semantic Retrieval (pgvector cosine distance) ---
        query_vec = compute_embedding(cleaned_query)
        dense_dist_map = {}
        dense_rank_map = {}
        if query_vec is not None:
            try:
                dist_col = BankKnowledgeChunk.embedding.cosine_distance(query_vec).label("distance")
                dist_rows = session.exec(select(BankKnowledgeChunk.id, dist_col)).all()
                for cid, dist_val in dist_rows:
                    if dist_val is not None:
                        dense_dist_map[cid] = float(dist_val)
                sorted_by_dense = sorted(dense_dist_map.keys(), key=lambda cid: dense_dist_map[cid])
                dense_rank_map = {cid: rank + 1 for rank, cid in enumerate(sorted_by_dense)}
            except Exception as e:
                print(f"[RAG Dense Retrieval] Notice: {e}")

        # --- CHANNEL 2: Sparse Lexical Retrieval (Keyword, Stem, Typo Fuzzy, Phrase Boosts) ---
        q_cities = {
            "pune": ("pune", "पुणे", "पुण्याची", "पुण्यात"),
            "mumbai": ("mumbai", "मुंबई", "मुंबईची", "मुंबईत"),
            "delhi": ("delhi", "दिल्ली", "नई दिल्ली", "नवी दिल्ली"),
        }
        mentioned_cities = [
            city for city, variants in q_cities.items()
            if any(v in cleaned_query for v in variants)
        ]
        wants_all_branches = any(
            w in cleaned_query
            for w in ("all branch", "how many", "total branch", "directory", "branch list", "offices", "सर्व शाखा", "किती शाखा", "सभी शाखा")
        )
        excluded_cids = set()

        sparse_score_map = {}
        for chunk in all_chunks:
            kw_set = set(re.findall(r"[\w\u0900-\u097F]+", chunk.keywords.lower()))
            title_set = set(re.findall(r"[\w\u0900-\u097F]+", chunk.title.lower()))
            content_set = set(re.findall(r"[\w\u0900-\u097F]+", f"{chunk.content_en} {chunk.content_hi} {chunk.content_mr}".lower()))
            fuzzy_vocab = [k for k in (kw_set | title_set) if k.isascii() and len(k) >= 4]

            score = 0
            for token in meaningful_tokens:
                if token in kw_set:
                    score += 4  # Direct keyword hit
                elif token in title_set:
                    score += 3  # Direct title hit
                elif token in content_set:
                    score += 1  # Content hit
                else:
                    matched_stem = False
                    # Root / prefix stem match (e.g. inflections like "बँकेची" -> "बँक" or "कामकाजाची" -> "कामकाज")
                    for kw in kw_set:
                        if len(token) >= 3 and len(kw) >= 3:
                            if token.startswith(kw) or kw.startswith(token):
                                score += 3
                                matched_stem = True
                                break
                    # Typo tolerance for misspelled banking terms (e.g. mumbay, satrday, workng, helplne)
                    if not matched_stem and token.isascii() and len(token) >= 4:
                        for kv in fuzzy_vocab:
                            if abs(len(kv) - len(token)) <= 2:
                                if difflib.SequenceMatcher(None, token, kv).ratio() >= 0.80:
                                    score += 3
                                    break

            # Boost exact multi-word key phrases (excluding individual city names handled below)
            for phrase in [
                "senior citizen", "वरिष्ठ नागरिक", "ज्येष्ठ नागरिक", "fixed deposit", "मुदत ठेव",
                "सावधि जमा", "1930", "toll free", "टोल फ्री", "ifsc", "ifsc code", "आयएफएससी", "working hours",
                "कामाची वेळ", "कामकाज", "voice transfer", "वॉयस ट्रांसफर", "व्हॉइस ट्रान्सफर", "वॉयस से पैसे",
                "धोखाधड़ी", "cyber fraud", "साइबर", "देनदारी", "zero liability", "जीरो देनदारी",
                "interest rate", "interest rates", "ब्याज दर", "व्याज दर", "branch address", "शाखा पत्ता",
                "premature withdrawal", "minimum balance", "average balance", "minimum average balance",
                "never ask", "ask for my", "शाखा", "शाखेचा", "शाखेची", "पत्ता", "पता"
            ]:
                if phrase in cleaned_query and phrase in f"{chunk.keywords} {chunk.title} {chunk.content_en} {chunk.content_hi} {chunk.content_mr}".lower():
                    score += 6

            # Specific city branch disambiguation: boost only the named city branch and exclude
            # unrelated single-city branches (and the all-branches summary when only one city is asked).
            if len(mentioned_cities) == 1:
                target_city = mentioned_cities[0]
                title_lower = chunk.title.lower()
                if target_city in title_lower:
                    score += 6
                elif any(other in title_lower for other in q_cities if other != target_city):
                    excluded_cids.add(chunk.id)
                    score = 0
                elif chunk.title.startswith("All Physical Branch") and not wants_all_branches:
                    excluded_cids.add(chunk.id)
                    score = 0

            # Specific product anchor boosts
            if is_fd_query and chunk.title.startswith("Fixed Deposit"):
                score += 8
            elif is_savings_query and chunk.title.startswith("Savings"):
                score += 8
            elif is_loan_query and chunk.title.startswith("Retail Loan"):
                score += 8
            elif is_rd_query and chunk.title.startswith("Recurring Deposit"):
                score += 8

            # Intent hierarchy: rates/policies priority over branch locators when no location intent is present
            if has_policy_intent and not has_location_intent:
                if chunk.category in ["rates", "limits", "compliance"] and any(t in kw_set for t in meaningful_tokens):
                    score += 4

            sparse_score_map[chunk.id] = score

        sorted_by_sparse = sorted(all_chunks, key=lambda c: sparse_score_map[c.id], reverse=True)
        sparse_rank_map = {c.id: rank + 1 for rank, c in enumerate(sorted_by_sparse)}

        # --- CHANNEL 3: Reciprocal Rank Fusion (Score-Aware RRF: k=60) ---
        max_sparse = max(sparse_score_map.values()) if sparse_score_map else 1
        max_dense_sim = max([max(0.0, 1.0 - d) for d in dense_dist_map.values()]) if dense_dist_map else 1.0

        rrf_score_map = {}
        for chunk in all_chunks:
            cid = chunk.id
            s_score = sparse_score_map.get(cid, 0)
            s_rank = sparse_rank_map.get(cid, len(all_chunks))
            d_dist = dense_dist_map.get(cid, 2.0)
            d_sim = max(0.0, 1.0 - d_dist)
            d_rank = dense_rank_map.get(cid, len(all_chunks))

            if max_sparse >= 4:
                s_weight = (s_score / max_sparse)
            else:
                s_weight = (s_score / 12.0)
            d_weight = (d_sim / max_dense_sim) if max_dense_sim > 0 else 0.0

            rrf_s = (s_weight / (60.0 + s_rank)) if s_score > 0 else 0.0
            rrf_d = (d_weight / (60.0 + d_rank)) if d_sim >= 0.20 else 0.0

            # Modest product tie-breaker so primary topic wins rank 1 without drowning out
            # secondary topics in two-part questions under sparse-only relative cutoffs.
            anchor_boost = 0.0
            if is_fd_query and chunk.title.startswith("Fixed Deposit"):
                anchor_boost = 0.004
            elif is_savings_query and chunk.title.startswith("Savings"):
                anchor_boost = 0.004
            elif is_loan_query and chunk.title.startswith("Retail Loan"):
                anchor_boost = 0.004
            elif is_rd_query and chunk.title.startswith("Recurring Deposit"):
                anchor_boost = 0.004

            if cid in excluded_cids:
                rrf_score_map[cid] = 0.0
                continue
            rrf_score_map[cid] = rrf_s + rrf_d + anchor_boost

        def _chunk_passes_floor(c: BankKnowledgeChunk) -> bool:
            if c.id in excluded_cids:
                return False
            s_sc = sparse_score_map.get(c.id, 0)
            d_s = max(0.0, 1.0 - dense_dist_map.get(c.id, 2.0))
            return (
                (s_sc >= 4)
                or (d_s >= DENSE_ONLY_SIM_FLOOR)
                or (s_sc >= 2 and d_s >= 0.35)
            )

        ranked_chunks = sorted(all_chunks, key=lambda c: (rrf_score_map[c.id], -(c.id or 0)), reverse=True)
        confident_chunks = [
            c for c in ranked_chunks if _chunk_passes_floor(c) and rrf_score_map.get(c.id, 0.0) > 0.0
        ]

        # --- AGENTIC CRAG CONFIDENCE GATEKEEPER + TOP-K SELECTION ---
        if confident_chunks:
            best_chunk = confident_chunks[0]
            best_sparse_score = sparse_score_map.get(best_chunk.id, 0)
            best_rrf_score = rrf_score_map.get(best_chunk.id, 0.0)
            best_dense_sim = max(0.0, 1.0 - dense_dist_map.get(best_chunk.id, 2.0))

            k_limit = top_k if (top_k is not None and top_k >= 1) else get_rag_top_k()
            rrf_cutoff = best_rrf_score * RELATIVE_SCORE_CUTOFF

            selected_chunks = [best_chunk]
            for cand in confident_chunks[1:]:
                if len(selected_chunks) >= k_limit:
                    break
                if rrf_score_map[cand.id] >= rrf_cutoff:
                    selected_chunks.append(cand)

            chunks_payload: List[Dict[str, Any]] = []
            for c in selected_chunks:
                c_date = (c.last_updated or _read_doc_last_updated(c.doc_id)).strip()
                c_text = _chunk_content_for_lang(c, lang_clean)
                c_dense_sim = max(0.0, 1.0 - dense_dist_map.get(c.id, 2.0))
                chunks_payload.append(
                    {
                        "id": c.id,
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "category": c.category,
                        "text": c_text,
                        "content_en": c.content_en,
                        "content_hi": c.content_hi,
                        "content_mr": c.content_mr,
                        "last_updated": c_date,
                        "score": sparse_score_map.get(c.id, 0),
                        "rrf_score": round(rrf_score_map.get(c.id, 0.0), 4),
                        "dense_similarity": round(c_dense_sim, 4),
                    }
                )

            primary_date = chunks_payload[0]["last_updated"]
            policy_note = format_policy_date_note(primary_date)
            top_chunk_answer = f"{chunks_payload[0]['text']} {policy_note}".strip()
            formatted_answer = (
                "\n\n".join(f"[{cp['title']}]\n{cp['text']}" for cp in chunks_payload)
                + f"\n\n{policy_note}"
            )

            return {
                "found": True,
                "answer": formatted_answer,
                "top_chunk_answer": top_chunk_answer,
                "title": best_chunk.title,
                "category": best_chunk.category,
                "last_updated": primary_date,
                "chunks": chunks_payload,
                "score": best_sparse_score,
                "rrf_score": round(best_rrf_score, 4),
                "dense_similarity": round(best_dense_sim, 4),
                "detected_language": lang_clean,
            }
        else:
            top_candidate = ranked_chunks[0] if ranked_chunks else None
            cand_sparse = sparse_score_map.get(top_candidate.id, 0) if top_candidate else 0
            cand_rrf = rrf_score_map.get(top_candidate.id, 0.0) if top_candidate else 0.0
            cand_dense = max(0.0, 1.0 - dense_dist_map.get(top_candidate.id, 2.0)) if top_candidate else 0.0
            return {
                "found": False,
                "answer": _not_found_fallback_text(lang_clean),
                "title": None,
                "category": None,
                "last_updated": None,
                "chunks": [],
                "score": cand_sparse,
                "rrf_score": round(cand_rrf, 4),
                "dense_similarity": round(cand_dense, 4),
                "detected_language": lang_clean,
            }

