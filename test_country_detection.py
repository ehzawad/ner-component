from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline
import random

# Load the Bengali NER model
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained("sagorsarker/mbert-bengali-ner")
model = AutoModelForTokenClassification.from_pretrained("sagorsarker/mbert-bengali-ner")
nlp = pipeline("ner", model=model, tokenizer=tokenizer, grouped_entities=True)

# List of countries in Bengali (195 UN recognized countries)
countries_bengali = [
    "বাংলাদেশ", "ভারত", "পাকিস্তান", "চীন", "জাপান", "দক্ষিণ কোরিয়া", "উত্তর কোরিয়া",
    "থাইল্যান্ড", "মালয়েশিয়া", "সিঙ্গাপুর", "ইন্দোনেশিয়া", "ফিলিপাইন", "ভিয়েতনাম",
    "কম্বোডিয়া", "লাওস", "মিয়ানমার", "নেপাল", "ভুটান", "শ্রীলঙ্কা", "মালদ্বীপ",
    "আফগানিস্তান", "ইরান", "ইরাক", "সৌদি আরব", "সংযুক্ত আরব আমিরাত", "কাতার", "কুয়েত",
    "ওমান", "ইয়েমেন", "জর্ডান", "লেবানন", "সিরিয়া", "ইসরায়েল", "প্যালেস্টাইন",
    "তুরস্ক", "সাইপ্রাস", "জর্জিয়া", "আর্মেনিয়া", "আজারবাইজান",
    "যুক্তরাষ্ট্র", "কানাডা", "মেক্সিকো", "ব্রাজিল", "আর্জেন্টিনা", "চিলি", "পেরু",
    "কলম্বিয়া", "ভেনেজুয়েলা", "ইকুয়েডর", "বলিভিয়া", "প্যারাগুয়ে", "উরুগুয়ে",
    "যুক্তরাজ্য", "ফ্রান্স", "জার্মানি", "ইতালি", "স্পেন", "পর্তুগাল", "নেদারল্যান্ডস",
    "বেলজিয়াম", "সুইজারল্যান্ড", "অস্ট্রিয়া", "সুইডেন", "নরওয়ে", "ডেনমার্ক",
    "ফিনল্যান্ড", "আইসল্যান্ড", "আয়ারল্যান্ড", "পোল্যান্ড", "চেক প্রজাতন্ত্র",
    "স্লোভাকিয়া", "হাঙ্গেরি", "রোমানিয়া", "বুলগেরিয়া", "গ্রীস", "ক্রোয়েশিয়া",
    "সার্বিয়া", "স্লোভেনিয়া", "বসনিয়া", "আলবেনিয়া", "মন্টিনিগ্রো", "উত্তর মেসিডোনিয়া",
    "রাশিয়া", "ইউক্রেন", "বেলারুশ", "লিথুয়ানিয়া", "লাটভিয়া", "এস্তোনিয়া",
    "মলদোভা", "কাজাখস্তান", "উজবেকিস্তান", "তুর্কমেনিস্তান", "তাজিকিস্তান", "কিরগিজস্তান",
    "মঙ্গোলিয়া", "অস্ট্রেলিয়া", "নিউজিল্যান্ড", "পাপুয়া নিউগিনি", "ফিজি",
    "মিসর", "লিবিয়া", "সুদান", "আলজেরিয়া", "মরক্কো", "তিউনিসিয়া", "ইথিওপিয়া",
    "কেনিয়া", "তানজানিয়া", "উগান্ডা", "রুয়ান্ডা", "নাইজেরিয়া", "ঘানা", "সেনেগাল",
    "দক্ষিণ আফ্রিকা", "জিম্বাবুয়ে", "বতসোয়ানা", "নামিবিয়া", "মোজাম্বিক", "জাম্বিয়া",
    "মালাউই", "সোমালিয়া", "জিবুতি", "এরিত্রিয়া", "ক্যামেরুন", "আইভরি কোস্ট",
    "বুর্কিনা ফাসো", "মালি", "নাইজার", "চাদ", "মধ্য আফ্রিকান প্রজাতন্ত্র",
    "কঙ্গো", "গণতান্ত্রিক কঙ্গো", "গ্যাবন", "অ্যাঙ্গোলা", "লাইবেরিয়া", "সিয়েরা লিওন",
    "গিনি", "টোগো", "বেনিন", "মরিতানিয়া", "মাদাগাস্কার", "মরিশাস", "কমোরোস",
    "সেশেলস", "কাবো ভার্দে", "সাও টোমে", "গাম্বিয়া", "গিনি-বিসাউ", "ইকুয়েটোরিয়াল গিনি",
    "বুরুন্ডি", "লেসোথো", "সোয়াজিল্যান্ড", "কোস্টারিকা", "পানামা", "কিউবা",
    "জ্যামাইকা", "হাইতি", "ডোমিনিকান প্রজাতন্ত্র", "ত্রিনিদাদ ও টোবাগো",
    "বার্বাডোস", "বাহামাস", "গ্রেনাডা", "সেন্ট লুসিয়া", "নিকারাগুয়া",
    "হন্ডুরাস", "এল সালভাদর", "গুয়াতেমালা", "বেলিজ", "সুরিনাম", "গায়ানা",
    "মন্টেনিগ্রো", "কসোভো", "লুক্সেমবার্গ", "মাল্টা", "লিচেনস্টাইন", "মোনাকো",
    "সান মারিনো", "ভ্যাটিকান", "আন্দোরা", "ব্রুনাই", "পূর্ব তিমুর", "সলোমন দ্বীপপুঞ্জ",
    "ভানুয়াতু", "সামোয়া", "টোঙ্গা", "মাইক্রোনেশিয়া", "পালাউ", "মার্শাল দ্বীপপুঞ্জ",
    "কিরিবাতি", "তুভালু", "নাউরু"
]

print(f"Total countries in the list: {len(countries_bengali)}")

# Bengali sentence templates
sentence_templates = [
    "আমি {} ভ্রমণ করতে চাই।",
    "{} একটি সুন্দর দেশ।",
    "আমার বন্ধু {} থেকে এসেছে।",
    "{}-এ অনেক পর্যটক যায়।",
    "আমি {} যাব।",
    "আমার ভাই {}-তে থাকে।",
    "{} সম্পর্কে আমি অনেক শুনেছি।",
    "আমি {}-এর সংস্কৃতি পছন্দ করি।",
    "{} খুব উন্নত দেশ।",
    "আমরা {} ভ্রমণ করেছি।",
    "{}-এর খাবার অসাধারণ।",
    "আমার পরিবার {}-এ বাস করে।",
    "{} আমার প্রিয় দেশ।",
    "গতকাল আমি {}-এ গিয়েছিলাম।",
    "{}-এর রাজধানী খুব সুন্দর।",
    "আমি {} দেখতে চাই।",
    "{} একটি ছোট দেশ।",
    "আমার স্বপ্ন {} যাওয়া।",
    "{}-এর মানুষ খুব ভালো।",
    "আমি {}-এ জন্মেছি।"
]

# Generate 200 sentences
print("\nGenerating 200 Bengali sentences with country names...")
sentences = []
used_countries = []

for i in range(200):
    country = random.choice(countries_bengali)
    template = random.choice(sentence_templates)
    sentence = template.format(country)
    sentences.append(sentence)
    used_countries.append(country)

# Test NER model on generated sentences
print("\nTesting NER model on generated sentences...")
detected_countries = 0
location_entities = []

for i, sentence in enumerate(sentences):
    ner_results = nlp(sentence)
    
    # Check if any location entity was detected (LABEL_5 is typically location)
    has_location = False
    for entity in ner_results:
        entity_label = entity.get('entity_group', '')
        # Check for location labels (LABEL_5 or LOC or LOCATION)
        if 'LABEL_5' in entity_label or 'LOC' in entity_label.upper() or 'LOCATION' in entity_label.upper():
            has_location = True
            location_entities.append({
                'sentence': sentence,
                'country': used_countries[i],
                'detected': entity['word'],
                'score': entity['score'],
                'label': entity_label
            })
    
    if has_location:
        detected_countries += 1
    
    # Print progress every 50 sentences
    if (i + 1) % 50 == 0:
        print(f"Processed {i + 1}/200 sentences...")

# Calculate statistics
detection_rate = (detected_countries / 200) * 100
unique_countries_used = len(set(used_countries))

# Print results
print("\n" + "="*80)
print("RESULTS")
print("="*80)
print(f"Total countries in world list: {len(countries_bengali)}")
print(f"Total sentences generated: 200")
print(f"Unique countries used: {unique_countries_used}")
print(f"Sentences with detected location entities: {detected_countries}/200")
print(f"Detection rate: {detection_rate:.2f}%")
print("="*80)

# Show some examples of detected countries
print("\n" + "="*80)
print("SAMPLE DETECTIONS (First 20)")
print("="*80)
for i, item in enumerate(location_entities[:20]):
    print(f"\n{i+1}. Sentence: {item['sentence']}")
    print(f"   Expected Country: {item['country']}")
    print(f"   Detected Entity: {item['detected']} (Label: {item['label']}, Score: {item['score']:.4f})")

# Show some examples where nothing was detected
print("\n" + "="*80)
print("SAMPLE NON-DETECTIONS (First 10)")
print("="*80)
non_detected_count = 0
for i, sentence in enumerate(sentences):
    ner_results = nlp(sentence)
    has_location = any('LABEL_5' in entity.get('entity_group', '') or
                       'LOC' in entity.get('entity_group', '').upper() or 
                       'LOCATION' in entity.get('entity_group', '').upper() 
                       for entity in ner_results)
    
    if not has_location:
        non_detected_count += 1
        if non_detected_count <= 10:
            print(f"\n{non_detected_count}. Sentence: {sentence}")
            print(f"   Expected Country: {used_countries[i]}")
            print(f"   Detected Entities: {ner_results if ner_results else 'None'}")

print("\n" + "="*80)
print("Summary: The model detected location entities in {}/{} sentences ({:.2f}%)".format(
    detected_countries, 200, detection_rate))
print("="*80)
