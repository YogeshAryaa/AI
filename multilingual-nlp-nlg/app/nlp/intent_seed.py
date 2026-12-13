"""Small labelled seed set (en / hinglish / hi) used to bootstrap the intent model and evaluation.
Extend it (or add data/processed/intent_extra.jsonl) before relying on the classifier in production."""
SEED = {
 "greeting": {
  "en": ["hello", "hi there", "good morning", "hey", "hi, how are you", "good evening", "hello assistant"],
  "hinglish": ["namaste", "namaste kaise ho", "hello bhai", "kaise ho aap", "hey kya haal hai"],
  "hi": ["नमस्ते", "हेलो", "सुप्रभात", "आप कैसे हैं", "नमस्कार"]},
 "farewell": {
  "en": ["bye", "goodbye", "see you later", "thanks, bye", "ok thanks that is all", "talk to you soon"],
  "hinglish": ["alvida", "phir milenge", "chalo bye", "theek hai dhanyavaad bye", "ok bye"],
  "hi": ["धन्यवाद अलविदा", "बाय", "फिर मिलेंगे", "अलविदा", "शुक्रिया बाय बाय"]},
 "fact_lookup": {
  "en": ["what were october sales", "who is the manager of the project", "when was the report published",
         "what is the total revenue", "where is the head office located", "which vendor supplied the laptops",
         "show december cost", "show july revenue", "tell me september attendance", "give me the q3 profit"],
  "hinglish": ["october ki sales kitni thi", "revenue kitna hai", "kaun hai project manager", "report kab publish hui",
               "head office kahan hai", "laptops kis vendor ne diye", "november ki sales batao", "july ka cost dikhao", "q3 ka profit batao"],
  "hi": ["अक्टूबर की बिक्री कितनी थी", "कुल राजस्व क्या है", "रिपोर्ट कब प्रकाशित हुई", "प्रोजेक्ट मैनेजर कौन है",
         "मुख्य कार्यालय कहाँ है", "लैपटॉप किस विक्रेता ने दिए", "नवंबर की बिक्री बताओ", "जुलाई की लागत दिखाओ", "तीसरी तिमाही का मुनाफ़ा बताओ"]},
 "explanation": {
  "en": ["explain how the refund process works", "why did sales drop in october", "how does the approval workflow work",
         "explain the policy in detail", "describe the onboarding process", "why was the budget reduced"],
  "hinglish": ["refund process kaise kaam karta hai", "sales kyun gire", "approval workflow kaise chalta hai",
               "policy detail mein samjhao", "onboarding process explain karo", "budget kyun kam hua"],
  "hi": ["रिफंड प्रक्रिया कैसे काम करती है", "बिक्री क्यों घटी", "इसे विस्तार से समझाओ", "ऑनबोर्डिंग प्रक्रिया समझाइए",
         "बजट क्यों घटाया गया", "अनुमोदन प्रक्रिया कैसे चलती है"]},
 "summary": {
  "en": ["summarize the report", "give me a summary of the document", "short summary of chapter two",
         "tl;dr of this section", "brief overview of the policy", "summarise the key points"],
  "hinglish": ["report ka summary do", "document ka saar batao", "is section ka short summary", "policy ka overview do",
               "key points ka summary batao"],
  "hi": ["सारांश दीजिए", "रिपोर्ट का सारांश बताओ", "दस्तावेज़ का संक्षेप दो", "इस अध्याय का सार बताइए",
         "मुख्य बिंदुओं का सारांश"]},
 "comparison": {
  "en": ["compare october with november", "difference between plan a and plan b", "how does q1 compare to q2",
         "plan a vs plan b", "which is higher october or november", "compare it with november"],
  "hinglish": ["october aur november ki tulna karo", "plan a aur plan b mein antar batao", "q1 ki q2 se tulna karo",
               "iski tulna november se karo", "dono mein kya difference hai"],
  "hi": ["अक्टूबर और नवंबर की तुलना करो", "दोनों में अंतर बताओ", "प्लान ए और प्लान बी की तुलना", "इसकी तुलना नवंबर से करो",
         "कौन सा अधिक है अक्टूबर या नवंबर"]},
 "list_request": {
  "en": ["list all the products", "what are the main features", "name the departments", "give me the steps as a list",
         "list the top customers", "bullet points of the requirements"],
  "hinglish": ["sabhi products ki list do", "features list mein batao", "departments ke naam batao",
               "top customers ki list do", "requirements bullet points mein do"],
  "hi": ["सभी विभागों की सूची दो", "मुख्य बिंदु सूचीबद्ध करो", "सभी उत्पादों की सूची", "शीर्ष ग्राहकों की सूची दीजिए",
         "आवश्यकताएं बिंदुवार बताओ"]},
 "numerical": {
  "en": ["how much was the total expense", "how many employees joined", "what is the percentage growth",
         "what is the average order value", "count of orders in october", "how many units were sold"],
  "hinglish": ["kitne employees hain", "total kharcha kitna hua", "growth percentage kya hai", "average order value kitni hai",
               "october mein kitne orders aaye"],
  "hi": ["कितने कर्मचारी हैं", "कुल खर्च कितना हुआ", "वृद्धि का प्रतिशत क्या है", "औसत ऑर्डर मूल्य कितना है",
         "अक्टूबर में कितने ऑर्डर आए"]},
 "definition": {
  "en": ["what is gross margin", "define churn rate", "meaning of ebitda", "what does sla mean", "definition of net profit",
         "what is meant by attrition"],
  "hinglish": ["gross margin kya hota hai", "churn rate ka matlab", "ebitda kya hai", "sla ka full form kya hai",
               "net profit ki definition"],
  "hi": ["सकल मार्जिन क्या होता है", "चर्न रेट की परिभाषा", "ईबिटडा का मतलब क्या है", "शुद्ध लाभ की परिभाषा बताओ",
         "एसएलए का अर्थ क्या है"]},
 "follow_up": {
  "en": ["and what about november", "what about the previous month", "and for q2", "what else", "tell me more about it",
         "how about last year"],
  "hinglish": ["aur november ka kya", "uske baad kya", "aur q2 ke liye", "iske baare mein aur batao", "pichle saal ka kya"],
  "hi": ["और नवंबर का क्या", "इसके बारे में और बताओ", "और दूसरी तिमाही के लिए", "पिछले महीने का क्या", "और क्या"]},
 "clarification": {
  "en": ["what do you mean", "can you clarify that", "i did not understand", "please rephrase", "which one do you mean",
         "sorry, could you repeat that"],
  "hinglish": ["iska matlab kya hai samjha nahi", "thoda clear karo", "kya aap dobara bata sakte hain", "mujhe samajh nahi aaya",
               "kaunsa wala bol rahe ho"],
  "hi": ["मैं समझा नहीं", "इसका क्या मतलब है", "कृपया दोबारा बताइए", "मुझे समझ नहीं आया", "ज़रा स्पष्ट कीजिए"]},
 "out_of_scope": {
  "en": ["what is the weather today", "tell me a joke", "who won the cricket match", "write me a poem",
         "recommend a good movie", "book a flight for me"],
  "hinglish": ["aaj mausam kaisa hai", "ek joke sunao", "cricket match kaun jeeta", "mujhe ek kavita likh do",
               "koi achhi movie batao"],
  "hi": ["आज का मौसम कैसा है", "मुझे कविता सुनाओ", "एक चुटकुला सुनाओ", "क्रिकेट मैच कौन जीता", "कोई अच्छी फिल्म बताओ"]},
}
INTENTS = list(SEED.keys())


def seed_rows():
    return [(t, label, lang) for label, langs in SEED.items() for lang, texts in langs.items() for t in texts]
