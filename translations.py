def get_translated_message(key: str, lang: str, **kwargs) -> str:
    lang = (lang or "en-in").lower().strip()
    
    translations = {
        "cancel_success": {
            "en-in": "Transfer cancelled successfully.",
            "hi-in": "स्थानांतरण सफलतापूर्वक रद्द कर दिया गया।",
            "mr-in": "हस्तांतरण यशस्वीरित्या रद्द केले गेले."
        },
        "transfer_success": {
            "en-in": "MPIN verified successfully. Sent ₹{amount} to {recipient_name} from your {source} account. Your new {source} balance is ₹{new_balance}.",
            "hi-in": "एमपीआईएन सफलतापूर्वक सत्यापित किया गया। आपके {source} खाते से {recipient_name} को ₹{amount} भेज दिए गए हैं। आपका नया {source} बैलेंस ₹{new_balance} है।",
            "mr-in": "एमपीायन यशस्वीरित्या सत्यापित केले गेले. आपल्या {source} खात्यातून {recipient_name} ला ₹{amount} पाठवले गेले आहेत. आपले नवीन {source} शिल्लक ₹{new_balance} आहे."
        },
        "transfer_success_face": {
            "en-in": "Face verified. Sent ₹{amount} to {recipient_name} from your {source} account. Your new {source} balance is ₹{new_balance}.",
            "hi-in": "चेहरा सत्यापित हो गया। आपके {source} खाते से {recipient_name} को ₹{amount} भेज दिए गए हैं। आपका नया {source} बैलेंस ₹{new_balance} है।",
            "mr-in": "चेहरा यशस्वीरित्या सत्यापित झाला. आपल्या {source} खात्यातून {recipient_name} ला ₹{amount} पाठवले गेले आहेत. आपले नवीन {source} शिल्लक ₹{new_balance} आहे."
        },
        "transfer_success_face_mpin": {
            "en-in": "Face and MPIN verified. Sent ₹{amount} to {recipient_name} from your {source} account. Your new {source} balance is ₹{new_balance}.",
            "hi-in": "चेहरा और एमपीआईएन सत्यापित हो गए। आपके {source} खाते से {recipient_name} को ₹{amount} भेज दिए गए हैं। आपका नया {source} बैलेंस ₹{new_balance} है।",
            "mr-in": "चेहरा आणि एमपीआयएन यशस्वीरित्या सत्यापित झाले. आपल्या {source} खात्यातून {recipient_name} ला ₹{amount} पाठवले गेले आहेत. आपले नवीन {source} शिल्लक ₹{new_balance} आहे."
        },
        "transfer_failed": {
            "en-in": "Failed to execute transfer: {error}",
            "hi-in": "स्थानांतरण निष्पादित करने में विफल: {error}",
            "mr-in": "हस्तांतरण करण्यात अयशस्वी: {error}"
        },
        "too_many_attempts": {
            "en-in": "Too many incorrect MPIN attempts. The transfer has been cancelled, and you are being logged out for security.",
            "hi-in": "अमान्य एमपीआईएन के बहुत अधिक प्रयास। स्थानांतरण रद्द कर दिया गया है, और सुरक्षा के लिए आपको लॉग आउट किया जा रहा है।",
            "mr-in": "अनेक अमान्य एमपीआयएनचे प्रयत्न. हस्तांतरण रद्द केले गेले आहे, आणि सुरक्षेसाठी आपल्याला लॉग आउट केले जात आहे."
        },
        "mpin_locked": {
            "en-in": "Too many incorrect MPIN attempts. Transfers are temporarily locked for security. Please try again in {minutes} minutes.",
            "hi-in": "अमान्य एमपीआईएन के बहुत अधिक प्रयास। सुरक्षा के लिए स्थानांतरण अस्थायी रूप से लॉक कर दिया गया है। कृपया {minutes} मिनट बाद पुनः प्रयास करें।",
            "mr-in": "अनेक अमान्य एमपीआयएनचे प्रयत्न. सुरक्षेसाठी हस्तांतरण तात्पुरते लॉक केले आहे. कृपया {minutes} मिनिटांनंतर पुन्हा प्रयत्न करा."
        },
        "incorrect_mpin": {
            "en-in": "Incorrect MPIN. You have {remaining_attempts} {attempt_word} remaining. Please try again, or say 'cancel' to abort the transfer.",
            "hi-in": "गलत एमपीआईएन। आपके पास {remaining_attempts} {attempt_word} शेष हैं। कृपया पुन: प्रयास करें, या रद्द करने के लिए 'cancel' कहें।",
            "mr-in": "चुकीचा एमपीआयएन. आपल्याकडे {remaining_attempts} {attempt_word} शिल्लक आहेत. कृपया पुन्हा प्रयत्न करा, किंवा रद्द करण्यासाठी 'cancel' म्हणा."
        },
        "pending_transfer_prompt": {
            "en-in": "You have a pending transfer of ₹{amount} to {recipient_name}. Please enter or state your 4-digit MPIN to confirm, or say 'cancel' to abort.",
            "hi-in": "आपका {recipient_name} को ₹{amount} का स्थानांतरण लंबित है। पुष्टि करने के लिए कृपया अपना 4-अंकीय एमपीआईएन दर्ज करें या बोलें, या रद्द करने के लिए 'cancel' कहें।",
            "mr-in": "आपले {recipient_name} ला ₹{amount} चे हस्तांतरण प्रलंबित आहे. पुष्टी करण्यासाठी कृपया आपला 4-अंकी एमपीआयएन टाका किंवा बोला, किंवा रद्द करण्यासाठी 'cancel' म्हणा."
        },
        "never_share_pin": {
            "en-in": "For your security, never share your PIN or password in chat. I have not stored or processed that message.",
            "hi-in": "आपकी सुरक्षा के लिए, चैट में कभी भी अपना पिन या पासवर्ड साझा न करें। मैंने वह संदेश सहेजा या संसाधित नहीं किया है।",
            "mr-in": "तुमच्या सुरक्षेसाठी, चॅटमध्ये कधीही तुमचा पिन किंवा पासवर्ड शेअर करू नका. मी तो संदेश जतन किंवा प्रक्रिया केलेला नाही."
        },
        "transfer_expired": {
            "en-in": "This transfer request expired. Please ask again.",
            "hi-in": "यह स्थानांतरण अनुरोध समाप्त हो गया है। कृपया फिर से अनुरोध करें।",
            "mr-in": "ही हस्तांतरण विनंती कालबाह्य झाली आहे. कृपया पुन्हा विनंती करा."
        },
        "transfer_cancelled": {
            "en-in": "Transfer cancelled.",
            "hi-in": "स्थानांतरण रद्द कर दिया गया।",
            "mr-in": "हस्तांतरण रद्द केले."
        },
        "pending_transfer_face_prompt": {
            "en-in": "Sending Rs {amount} to {recipient_name}. Look at the camera to approve, or say cancel.",
            "hi-in": "{recipient_name} को Rs {amount} भेज रहे हैं। स्वीकृत करने के लिए कैमरे की ओर देखें, या रद्द करने के लिए cancel कहें।",
            "mr-in": "{recipient_name} यांना Rs {amount} पाठवत आहोत. मंजूर करण्यासाठी कॅमेऱ्याकडे पहा, किंवा रद्द करण्यासाठी cancel म्हणा."
        },
        "pending_transfer_face_mpin_prompt": {
            "en-in": "Sending Rs {amount} to {recipient_name}. Enter your MPIN and look at the camera to approve, or say cancel.",
            "hi-in": "{recipient_name} को Rs {amount} भेज रहे हैं। स्वीकृत करने के लिए अपना MPIN दर्ज करें और कैमरे की ओर देखें, या रद्द करने के लिए cancel कहें।",
            "mr-in": "{recipient_name} यांना Rs {amount} पाठवत आहोत. मंजूर करण्यासाठी तुमचा MPIN टाका आणि कॅमेऱ्याकडे पहा, किंवा रद्द करण्यासाठी cancel म्हणा."
        },
        "reason_over_per_tx": {
            "en-in": "MPIN needed for payments above Rs {face_only_max}.",
            "hi-in": "Rs {face_only_max} से अधिक के भुगतान के लिए MPIN आवश्यक है।",
            "mr-in": "Rs {face_only_max} पेक्षा जास्त रकमेच्या पेमेंटसाठी MPIN आवश्यक आहे."
        },
        "reason_over_rolling_cap": {
            "en-in": "MPIN needed: you have used Rs {rolling_total} of your Rs {face_only_cap} face-only limit in the last 24 hours.",
            "hi-in": "MPIN आवश्यक है: आपने पिछले 24 घंटों में अपनी Rs {face_only_cap} की फेस-ओनली सीमा में से Rs {rolling_total} का उपयोग किया है।",
            "mr-in": "MPIN आवश्यक आहे: तुम्ही गेल्या 24 तासांत तुमच्या Rs {face_only_cap} च्या फेस-ओनली मर्यादेपैकी Rs {rolling_total} वापरले आहेत."
        },
        "transfer_amount_clarification": {
            "en-in": "I want to be sure I have the amount right. Please say just the amount and the name again, for example: send 200 rupees to Alice.",
            "hi-in": "मैं राशि के बारे में सुनिश्चित होना चाहता हूँ। कृपया केवल राशि और नाम फिर से बोलें, उदाहरण के लिए: send 200 rupees to Alice.",
            "mr-in": "रकमेबद्दल मला खात्री करायची आहे. कृपया फक्त रक्कम आणि नाव पुन्हा सांगा, उदाहरणार्थ: send 200 rupees to Alice."
        },
        "fast_balance_summary": {
            "en-in": "Your account balances are:\n- Savings Account: ₹{savings_balance}\n- Checking Account: ₹{checking_balance}",
            "hi-in": "आपके खाते की शेष राशि है:\n- बचत खाता: ₹{savings_balance}\n- चालू खाता: ₹{checking_balance}",
            "mr-in": "तुमच्या खात्यातील शिल्लक खालीलप्रमाणे आहे:\n- बचत खाते: ₹{savings_balance}\n- चालू खाते: ₹{checking_balance}"
        },
        "fast_no_txs": {
            "en-in": "No transactions found in your history.",
            "hi-in": "आपके इतिहास में कोई लेन-देन नहीं मिला।",
            "mr-in": "तुमच्या इतिहासामध्ये कोणतेही व्यवहार आढळले नाहीत."
        },
        "fast_tx_header": {
            "en-in": "Here are the last {count} transactions in your history:\n\n| Date | Description | Category | Type | Amount |\n| :--- | :--- | :--- | :--- | :--- |\n",
            "hi-in": "आपके इतिहास में पिछले {count} लेन-देन यहाँ हैं:\n\n| दिनांक | विवरण | श्रेणी | प्रकार | राशि |\n| :--- | :--- | :--- | :--- | :--- |\n",
            "mr-in": "तुमच्या इतिहासातील शेवटचे {count} व्यवहार येथे आहेत:\n\n| तारीख | तपशील | श्रेणी | प्रकार | रक्कम |\n| :--- | :--- | :--- | :--- | :--- |\n"
        },
        "speech_details_cue": {
            "en-in": "Here are your details on the screen.",
            "hi-in": "आपकी जानकारी स्क्रीन पर है।",
            "mr-in": "तुमची माहिती स्क्रीनवर आहे."
        },
        "pw_too_short": {
            "en-in": "Use at least 8 characters.",
            "hi-in": "कम से कम 8 अक्षर उपयोग करें।",
            "mr-in": "किमान 8 अक्षरे वापरा."
        },
        "pw_too_long": {
            "en-in": "Password must be 128 characters or fewer.",
            "hi-in": "पासवर्ड 128 अक्षरों या उससे कम का होना चाहिए।",
            "mr-in": "पासवर्ड 128 अक्षरे किंवा त्यापेक्षा कमी असावा."
        },
        "pw_too_common": {
            "en-in": "This password is too common. Please choose a stronger one.",
            "hi-in": "यह पासवर्ड बहुत आम है। कृपया अधिक मजबूत पासवर्ड चुनें।",
            "mr-in": "हा पासवर्ड खूप सामान्य आहे. कृपया अधिक मजबूत पासवर्ड निवडा."
        },
        "pw_contains_identity": {
            "en-in": "Don't use your name or username in your password.",
            "hi-in": "अपने पासवर्ड में अपना नाम या उपयोगकर्ता नाम न डालें।",
            "mr-in": "तुमच्या पासवर्डमध्ये तुमचे नाव किंवा वापरकर्ता नाव वापरू नका."
        },
        "pw_contains_context": {
            "en-in": "Avoid using words like 'nidhivani', 'bank', or 'password'.",
            "hi-in": "अपने पासवर्ड में 'nidhivani', 'bank', या 'password' जैसे शब्दों का उपयोग न करें।",
            "mr-in": "तुमच्या पासवर्डमध्ये 'nidhivani', 'bank', किंवा 'password' सारखे शब्द वापरू नका."
        },
        "pw_simple_pattern": {
            "en-in": "Avoid simple repeated characters or sequences like aaaaaaaa or 12345678.",
            "hi-in": "एक ही अक्षर को दोहराने या 12345678 जैसे आसान क्रम का उपयोग करने से बचें।",
            "mr-in": "एकाच अक्षराची पुनरावृत्ती किंवा 12345678 सारखा सोपा क्रम वापरणे टाळा."
        },
        "pw_breached": {
            "en-in": "This password appeared in a known data breach. Please choose a different one.",
            "hi-in": "यह पासवर्ड पहले किसी डेटा ब्रीच में सामने आ चुका है। कृपया कोई दूसरा चुनें।",
            "mr-in": "हा पासवर्ड आधीच्या डेटा लीकमध्ये आढळला आहे. कृपया वेगळा पासवर्ड निवडा."
        },
        "mpin_invalid_format": {
            "en-in": "MPIN must be a 4-digit number.",
            "hi-in": "एमपीआईएन 4 अंकों की संख्या होनी चाहिए।",
            "mr-in": "एमपीआयएन हा 4 अंकी क्रमांक असावा."
        },
        "mpin_too_weak": {
            "en-in": "Choose a stronger 4-digit MPIN (avoid repeated, sequential, or very common PINs).",
            "hi-in": "अधिक सुरक्षित 4-अंकीय एमपीआईएन चुनें (दोहराए जाने वाले, क्रमिक या आम पिन से बचें)।",
            "mr-in": "अधिक मजबूत 4-अंकी एमपीआयएन निवडा (समान, क्रमिक किंवा सामान्य पिन टाळा)."
        },
        "llm_unavailable": {
            "en-in": "I'm having trouble answering right now. Please try again in a minute. Balance, history and transfers still work.",
            "hi-in": "मुझे अभी उत्तर देने में समस्या आ रही है। कृपया एक मिनट में पुनः प्रयास करें। बैलेंस, इतिहास और ट्रांसफर अभी भी काम करते हैं।",
            "mr-in": "मला आत्ता उत्तर देण्यात अडचण येत आहे. कृपया एक मिनिटाने पुन्हा प्रयत्न करा. शिल्लक, इतिहास आणि ट्रान्सफर अजूनही सुरू आहेत."
        },
        "login_failed": {
            "en-in": "Login failed. Check your details and try again.",
            "hi-in": "लॉगिन विफल रहा। अपना विवरण जांचें और पुनः प्रयास करें।",
            "mr-in": "लॉगिन अयशस्वी झाले. तुमचा तपशील तपासा आणि पुन्हा प्रयत्न करा."
        },
        "face_verification_failed": {
            "en-in": "Face verification failed.",
            "hi-in": "चेहरे का सत्यापन विफल रहा।",
            "mr-in": "चेहऱ्याची पडताळणी अयशस्वी झाली."
        },
        "reset_verification_failed": {
            "en-in": "Incorrect username or security answer.",
            "hi-in": "गलत उपयोगकर्ता नाम या सुरक्षा उत्तर।",
            "mr-in": "चुकीचे वापरकर्ता नाव किंवा सुरक्षा उत्तर."
        }
    }
    
    lang_key = lang if lang in ["hi-in", "mr-in"] else "en-in"
    msg_template = translations.get(key, {}).get(lang_key, translations.get(key, {}).get("en-in", ""))
    
    return msg_template.format(**kwargs)

def get_simulation_message(key: str, lang: str, **kwargs) -> str:
    lang = (lang or "en-in").lower().strip()
    
    sim_translations = {
        "no_other_users": {
            "en-in": "[Simulation Mode] No other users found in database to transfer money to.",
            "hi-in": "[सिमुलेशन मोड] पैसे ट्रांसफर करने के लिए डेटाबेस में कोई अन्य उपयोगकर्ता नहीं मिला।",
            "mr-in": "[सिम्युलेशन मोड] पैसे पाठवण्यासाठी डेटाबेसमध्ये इतर कोणताही वापरकर्ता आढळला नाही."
        },
        "transfer_pending": {
            "en-in": "[Simulation Mode] You requested a transfer of ₹{amount} to {recipient_name} from your {source} account. To confirm and execute this transfer, please state or enter your 4-digit MPIN.",
            "hi-in": "[सिमुलेशन मोड] आपने अपने {source} खाते से {recipient_name} को ₹{amount} ट्रांसफर करने का अनुरोध किया है। इस ट्रांसफर की पुष्टि करने और निष्पादित करने के लिए, कृपया अपना 4-अंकीय एमपीआईएन बोलें या दर्ज करें।",
            "mr-in": "[सिम्युलेशन मोड] आपण आपल्या {source} खात्यातून {recipient_name} ला ₹{amount} हस्तांतरित करण्याची विनंती केली आहे. या हस्तांतरणाची पुष्टी करण्यासाठी आणि अंमलात आणण्यासाठी, कृपया आपला 4-अंकी एमपीआयएन बोला किंवा टाका."
        },
        "no_txs": {
            "en-in": "[Simulation Mode] No transactions found in your history.",
            "hi-in": "[सिमुलेशन मोड] आपके इतिहास में कोई लेन-देन नहीं मिला।",
            "mr-in": "[सिम्युलेशन मोड] तुमच्या इतिहासामध्ये कोणतेही व्यवहार आढळले नाहीत."
        },
        "tx_header": {
            "en-in": "[Simulation Mode] Here are your last {count} transactions:\n\n| Date | Description | Category | Type | Amount |\n| :--- | :--- | :--- | :--- | :--- |\n",
            "hi-in": "[सिमुलेशन मोड] आपके पिछले {count} लेन-देन यहाँ हैं:\n\n| दिनांक | विवरण | श्रेणी | प्रकार | राशि |\n| :--- | :--- | :--- | :--- | :--- |\n",
            "mr-in": "[सिम्युलेशन मोड] तुमचे शेवटचे {count} व्यवहार येथे आहेत:\n\n| तारीख | तपशील | श्रेणी | प्रकार | रक्कम |\n| :--- | :--- | :--- | :--- | :--- |\n"
        },
        "fd_details": {
            "en-in": "[Simulation Mode] Your fixed deposit {id} has a tenure of {tenure} and matures on {maturity_date}.",
            "hi-in": "[सिमुलेशन मोड] आपकी सावधि जमा (FD) {id} की अवधि {tenure} है और यह {maturity_date} को परिपक्व होगी।",
            "mr-in": "[सिम्युलेशन मोड] तुमच्या मुदत ठेवीचा (FD) {id} कालावधी {tenure} आहे आणि ती {maturity_date} रोजी परिपक्व होईल."
        },
        "no_fds": {
            "en-in": "You do not have any active Fixed Deposits in the database.",
            "hi-in": "डेटाबेस में आपकी कोई सक्रिय सावधि जमा (FD) नहीं है।",
            "mr-in": "डेटाबेसमध्ये तुमची कोणतीही सक्रिय मुदत ठेव (FD) नाही."
        },
        "default_welcome": {
            "en-in": "Welcome {name}! I can help with your balance, transaction history, transfers, fixed deposits, and bank policies.",
            "hi-in": "स्वागत है {name}! मैं आपके बैलेंस, लेन-देन इतिहास, ट्रांसफर, सावधि जमा और बैंक नीतियों में मदद कर सकता हूँ।",
            "mr-in": "स्वागत आहे {name}! मी तुम्हाला शिल्लक, व्यवहार इतिहास, ट्रान्सफर, मुदत ठेव आणि बँक धोरणांबाबत मदत करू शकतो."
        },
        "balance_details": {
            "en-in": "[Simulation Mode] Your account balances are:\n- Savings Account: ₹{savings_balance}\n- Checking Account: ₹{checking_balance}",
            "hi-in": "[सिमुलेशन मोड] आपके खाते की शेष राशि है:\n- बचत खाता: ₹{savings_balance}\n- चालू खाता: ₹{checking_balance}",
            "mr-in": "[सिम्युलेशन मोड] तुमच्या खात्यातील शिल्लक खालीलप्रमाणे आहे:\n- बचत खाते: ₹{savings_balance}\n- चालू खाते: ₹{checking_balance}"
        }
    }
    
    lang_key = lang if lang in ["hi-in", "mr-in"] else "en-in"
    msg_template = sim_translations.get(key, {}).get(lang_key, sim_translations.get(key, {}).get("en-in", ""))
    
    return msg_template.format(**kwargs)
