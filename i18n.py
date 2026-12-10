import streamlit as st

TEXT = {
    "en": {
        "tab_image": "Image Scan", "tab_video": "Video Scan", "tab_overview": "Overview",
        "tab_camera": "Live Camera", "tab_risk": "Risk", "tab_matches": "Local Matches",
        "tab_safety": "Safety",
        "real": "Real", "fake": "Fake", "review": "Needs Human Review",
        "upload_image": "Upload an image (JPG / PNG)",
        "no_image": "No image selected.",
        "safety_title": "Incident response guidance",
        "safety_warning": "If media may be manipulated or harmful, preserve the original and verify context before sharing. A model score alone does not establish authenticity.",
        "tip1": "Save the original file or screenshot.",
        "tip2": "Keep the source link, date, and time.",
        "tip3": "Report it to the platform where it was posted.",
        "tip4": "If it is harmful, contact a cybercrime or online safety office.",
        "tip5": "Do not forward it to other people unless you are reporting it officially.",
        "safety_caption": "DeepShield does not contact platforms or authorities, search external services, or remove content on your behalf.",
        "cyber_site": "Cyber help website:",
        "helpline": "Helpline / emergency number:",
        "helpline_note": "India cyber helpline, use local authority numbers when applicable",
        "search_title": "Check where else this image appears online",
        "search_caption": "DeepShield does not send your image anywhere. You upload it yourself on the site you choose.",
    },
    "hi": {
        "tab_image": "इमेज स्कैन", "tab_video": "वीडियो स्कैन", "tab_overview": "ओवरव्यू",
        "tab_camera": "लाइव कैमरा", "tab_risk": "जोखिम", "tab_matches": "लोकल मैच",
        "tab_safety": "सुरक्षा",
        "real": "असली", "fake": "नकली", "review": "मानवीय जाँच ज़रूरी",
        "upload_image": "इमेज अपलोड करें (JPG / PNG)",
        "no_image": "कोई इमेज चुनी नहीं गई।",
        "safety_title": "घटना होने पर क्या करें",
        "safety_warning": "अगर कोई मीडिया बदला हुआ या हानिकारक लगे, तो शेयर करने से पहले मूल फ़ाइल सुरक्षित रखें और संदर्भ की पुष्टि करें। सिर्फ़ मॉडल स्कोर से असलियत साबित नहीं होती।",
        "tip1": "मूल फ़ाइल या स्क्रीनशॉट सुरक्षित रखें।",
        "tip2": "सोर्स लिंक, तारीख़ और समय नोट कर लें।",
        "tip3": "जिस प्लेटफ़ॉर्म पर पोस्ट हुआ है, वहाँ रिपोर्ट करें।",
        "tip4": "अगर यह हानिकारक है, तो साइबर क्राइम या ऑनलाइन सुरक्षा कार्यालय से संपर्क करें।",
        "tip5": "इसे किसी और को फ़ॉरवर्ड न करें, सिवाय आधिकारिक रिपोर्ट के।",
        "safety_caption": "DeepShield आपकी ओर से प्लेटफ़ॉर्म या अधिकारियों से संपर्क नहीं करता, बाहरी सेवाओं में खोज नहीं करता और कंटेंट नहीं हटाता।",
        "cyber_site": "साइबर हेल्प वेबसाइट:",
        "helpline": "हेल्पलाइन / आपातकालीन नंबर:",
        "helpline_note": "भारत की साइबर हेल्पलाइन; अन्य जगह स्थानीय अधिकारियों के नंबर इस्तेमाल करें",
        "search_title": "देखें कि यह इमेज ऑनलाइन और कहाँ दिख रही है",
        "search_caption": "DeepShield आपकी इमेज कहीं नहीं भेजता। आप खुद अपनी पसंद की साइट पर इमेज अपलोड करते हैं।",
    },
}


def t(key):
    lang = st.session_state.get("lang", "en")
    return TEXT.get(lang, TEXT["en"]).get(key, TEXT["en"].get(key, key))