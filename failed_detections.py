from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers import pipeline
import random

# Load the Bengali NER model
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained("sagorsarker/mbert-bengali-ner")
model = AutoModelForTokenClassification.from_pretrained("sagorsarker/mbert-bengali-ner")
nlp = pipeline("ner", model=model, tokenizer=tokenizer, grouped_entities=True)

# List of countries in Bengali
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

# Generate 200 sentences with the same seed for consistency
random.seed(42)
sentences = []
used_countries = []

for i in range(200):
    country = random.choice(countries_bengali)
    template = random.choice(sentence_templates)
    sentence = template.format(country)
    sentences.append(sentence)
    used_countries.append(country)

print(f"Generated 200 sentences with {len(set(used_countries))} unique countries")
print("\nTesting NER model...\n")

# Test and collect failed detections
failed_detections = []

for i, sentence in enumerate(sentences):
    ner_results = nlp(sentence)
    
    # Check if location was detected (LABEL_5)
    has_location = False
    
    for entity in ner_results:
        if 'LABEL_5' in entity.get('entity_group', ''):
            has_location = True
            break
    
    if not has_location:
        failed_detections.append({
            'number': len(failed_detections) + 1,
            'sentence': sentence,
            'country': used_countries[i],
            'detected_entities': ner_results
        })

# Print all failed detections
print("="*100)
print(f"COUNTRIES THAT FAILED TO BE DETECTED AS LOCATIONS ({len(failed_detections)}/200)")
print("="*100)

# Get unique failed countries
failed_countries = {}
for item in failed_detections:
    country = item['country']
    if country not in failed_countries:
        failed_countries[country] = []
    failed_countries[country].append(item)

print(f"\nUnique countries that failed: {len(failed_countries)}")
print("\n" + "-"*100)
print("LIST OF FAILED COUNTRIES:")
print("-"*100)

for i, country in enumerate(sorted(failed_countries.keys()), 1):
    count = len(failed_countries[country])
    print(f"{i}. {country} - Failed {count} time(s)")

print("\n" + "="*100)
print("DETAILED FAILED DETECTIONS:")
print("="*100)

for item in failed_detections:
    print(f"\n{item['number']}. {item['sentence']}")
    print(f"   Expected Country: {item['country']}")
    print(f"   Detected Entities: ", end="")
    
    if not item['detected_entities']:
        print("None")
    else:
        # Show what was detected instead
        non_location_entities = [e for e in item['detected_entities'] if 'LABEL_5' not in e.get('entity_group', '')]
        if non_location_entities:
            entity_strs = []
            for e in non_location_entities:
                entity_strs.append(f"{e['word']} ({e['entity_group']})")
            print(", ".join(entity_strs))
        else:
            print("None")

print("\n" + "="*100)
print(f"Summary: {len(failed_detections)} sentences failed to detect location")
print(f"Unique countries failed: {len(failed_countries)}")
print("="*100)
