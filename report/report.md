---
title: "Specialised Models Pipeline for Lebanese Social Media Content"
subtitle: "Programming Languages for Data Science, Dr. Hussein Hazimeh, 2026–2027"
author: "Reem Rhayem (10659) and Rana Elhajj (10681), Lebanese University"
---

# 1. Introduction

This project (Project 1) analyses Arabic and Lebanese social media content from Python, using one specialised model per modality: an Arabic BERT model for sentiment, a second one for named entities, YOLO for object detection and Whisper for speech-to-text. The aims are to collect the data programmatically, turn model outputs into clean Python objects and study the results with reproducible code.

The source is the public Al Jadeed Facebook page, a Lebanese news outlet. News posts attract many comments, mostly in Lebanese dialect, which makes them a demanding test for Arabic models.

# 2. Data

## 2.1 Acquisition

Comments were scraped with the Apify actor `apify/facebook-comments-scraper`, called through `apify-client` on the posts listed in `data/post_urls.txt` (at most 40 results per post). Post images were found with `apify/facebook-posts-scraper` and downloaded with `requests`. Audio was downloaded from the post videos with `yt-dlp` and converted with ffmpeg to 16 kHz mono WAV. Only tracks between 30 seconds and 5 minutes are kept.

| Modality | Required | Collected |
|---|---|---|
| Comments | 500 | 1477 from 37 posts (1451 after cleaning) |
| Images | 10 | 30 downloaded, 1 duplicate removed, 11 kept |
| Audio | 5 tracks | 5 tracks, 15.7 minutes |

## 2.2 Cleaning

The `TextCleaner` class applies these steps:

- URLs are removed and `@` mentions are replaced by `[USER]`.
- Diacritics and tatweel are removed, and the alef and ya forms are unified.
- Characters repeated three times or more are reduced to two.
- Comments with no letters or digits left (16) and duplicates (10) are dropped.

Normalisation reduces spelling variation, which matters in dialect where the same word is written in many ways. It can also remove emphasis that carries emotion.

## 2.3 Ethics and anonymisation

Only public content was used and API keys are kept in `.env`, outside Git. Author names are replaced by identifiers such as `user_001`. Names of commenters found inside the text are replaced by `[USER]`, automatically and then by a manual pass. This is not guaranteed to be complete, especially for names written in Arabic script. Names of public figures are kept because they are the subject of the news and of the entity task.




# 3. Method and architecture

The pipeline has one stage for acquisition and one per modality:

1. Apify and `yt-dlp` write raw data to `data/`.
2. Comments are cleaned, then labelled with sentiment and entities.
3. Images are passed to YOLO, and detections become Python objects.
4. Audio is transcribed to one text file per track.
5. All results are written to `outputs/`.

```
Facebook (public) -> Apify / yt-dlp -> data/
  comments.csv -> TextCleaner -> Arabic BERT (sentiment) + NER
  images       -> YOLO11m     -> DetectedObject classes
  audio (wav)  -> Whisper     -> transcripts (.txt)
                                  -> outputs/ -> Streamlit demo
```

## 3.1 Model choices

| Task | Model | Reason |
|---|---|---|
| Sentiment | CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment | Arabic BERT aimed at dialectal text, with three classes |
| NER | hatmimoha/arabic-ner | Arabic BERT model with person, location and organisation types |
| Objects | yolo11m.pt | Pretrained detector with a good balance of speed and accuracy |
| Speech | faster-whisper small, int8, CPU | Runs on a laptop without a GPU |

The language of Whisper is forced to Arabic (`ar`), so that short noisy segments are not detected as another language.

# 4. Implementation

## 4.1 Code organisation

| Module | Main element | Role |
|---|---|---|
| scraping/apify_scraper.py | ApifyScraper | Comments, images and audio |
| text/cleaning.py | TextCleaner | Cleaning and normalisation |
| text/analyzer.py | TextAnalyzer | Sentiment and NER in batches of 16 |
| text/entities.py | top_entities | Entity normalisation and top 10 |
| vision/detector.py | ImageAnalyzer | Detection and attributes |
| vision/objects.py | DetectedObject | Base class and dynamic subclasses |
| speech/transcriber.py | SpeechTranscriber | Transcription and timing |
| evaluation/compare_sentiment.py | SentimentComparison | Second-model comparison |

`run_pipeline.py` runs the selected steps from the command line. Versions and model names are saved in `outputs/run_info.json` and seeds are fixed at 42.

## 4.2 Text processing

Comments longer than 512 tokens are truncated for sentiment. NER entities are grouped with the `first` aggregation strategy. Four light rules are applied afterwards: a preposition attached to a known place name is removed, country names tagged as organisations are relabelled as locations, and the name علي is discarded when it comes from the preposition على (a side effect of unifying the ya forms); and in the top-10 table, spellings that differ only by an attached و or a final ة/ه are counted together.

## 4.3 Object attributes and classes

Up to three objects are kept per image, preferring different labels and then higher confidence (minimum 0.25). An image is kept only if it has at least three distinct labels. Each object has three computed attributes:

- **Colour:** the most frequent HSV colour name inside the box.
- **Size:** relative box area, small below 5%, medium below 25%, otherwise large.
- **Position:** the third of the image width that holds the box centre.

Subclasses of `DetectedObject` are generated with `type()`, so a new YOLO label creates a new class without extra code. Each object provides `__repr__` and `to_dict()`.




# 5. Results

## 5.1 Sentiment

| Sentiment | Comments | Share | Mean confidence |
|---|---|---|---|
| negative | 883 | 60.9% | 0.87 |
| positive | 354 | 24.4% | 0.85 |
| neutral | 214 | 14.7% | 0.70 |

![Sentiment distribution of the comments](outputs/figures/sentiment_distribution.png){width=4.8in}

Negative comments clearly dominate, which is plausible for political news. These are model predictions, not verified labels, and a high confidence score does not mean the label is right.

### Examples judged correct

| Comment | Label | Score | Our reading |
|---|---|---|---|
| اشرف الناس اهل الحق | positive | 0.98 | Praise |
| حزب الزبالة الي الحاوية!😂 | negative | 1.00 | Insult |
| كيان صهيوني قذر ارهابي داعشي لقيط محتل دولة عربية | negative | 1.00 | Hostile |
| كنت وستبقي رمزا لارز لبنان الخالد الشامخ ... (long tribute) | positive | 0.99 | Warm tribute |
| هه برا برا ياكلب ههيي❤️🔥 | negative | 0.98 | Insult |

### Examples judged wrong or doubtful

| Comment | Label | Score | Our reading |
|---|---|---|---|
| كمان لبنان بدها تتقسم🫤 | positive | 0.53 | Worry, not positive |
| نعمم نجحت | neutral | 0.57 | Positive, not neutral |
| تحليل منطقي | neutral | 0.65 | Approval, not neutral |
| بيشبه مامون ابن كامل الضبع بمسلسل باب الحارة 😂 | positive | 0.85 | Mockery |
| يارب سترك وعفوك.. | positive | 0.86 | Anxious prayer, not clearly positive |
| و سلملي علي هيبة الدولة.. و السيادة.. و علي سور الوطن.. | positive | 0.98 | Sarcasm about the state, not praise |
| بس تراجعت عن قراراتها الدولة يعني علي السلام يا وطن | positive | 0.93 | Despair about the country |
| الله يعينك معاليك 🤨 | positive | 0.92 | Doubtful tone, the emoji signals criticism |
| الذكاء الصناعي يعمل اي شئ الا انو الاهلي ياخد الدوري السنادي 😂 | positive | 0.91 | Mockery of a football club |
| حاضر بابا سنفور بكرا بنخابرو، اي شي تاني ؟ 😊 | positive | 0.74 | Sarcastic reply |
| هل اصبحت الحماقة والجنون. معيارا لقيادة العالم.؟! | neutral | 0.70 | Criticism, so negative |
| يا قسطل: هيبة الدولة 😂😂 | positive | 0.95 | Mockery of the state |
| ماشاء الله هو جماعة السمن العربي والثريد 😂😂 | positive | 0.97 | Sarcasm, not praise |

The errors mostly involve irony, very short comments and religious formulas used to express worry.




## 5.2 Named entities

The model extracted 358 person, 299 location and 186 organisation mentions.

### Persons

| Rank | Entity | Count |
|---|---|---|
| 1 | نواف سلام | 9 |
| 2 | نواف | 9 |
| 3 | حسن | 8 |
| 4 | علي | 7 |
| 5 | ترامب | 6 |
| 6 | حسن زميرة | 6 |
| 7 | جوزيف عازار | 5 |
| 8 | جوزيف | 5 |
| 9 | جوزيف عون | 4 |
| 10 | شارل جبور | 4 |

### Locations

| Rank | Entity | Count |
|---|---|---|
| 1 | لبنان | 76 |
| 2 | بيروت | 33 |
| 3 | اسراييل | 22 |
| 4 | ايران | 20 |
| 5 | الجنوب | 15 |
| 6 | سوريا | 9 |
| 7 | العراق | 5 |
| 8 | اليابان | 5 |
| 9 | جنوب لبنان | 4 |
| 10 | طرابلس | 3 |

### Organisations

| Rank | Entity | Count |
|---|---|---|
| 1 | الجيش | 26 |
| 2 | حزب الله | 14 |
| 3 | الجيش اللبناني | 9 |
| 4 | حزب الشيطان | 4 |
| 5 | زميره | 3 |
| 6 | السعودية | 3 |
| 7 | الدفاع المدني | 3 |
| 8 | حزب المزابل | 3 |
| 9 | حزب المزابل الايراني | 3 |
| 10 | حزب المفرقعات | 2 |

The same person can appear under several forms (first name alone and full name), and these are counted separately. Common first names may refer to different people. Some insulting nicknames are tagged as organisations.




### Entity errors

Examples of wrong entities found in the comments:

| Entity | Model tag | What is wrong |
|---|---|---|
| سيبيريا | ORG | A place (Siberia), not an organisation |
| الكوسا | LOC | A vegetable in a joke, not a place |
| الكاتيوشا | LOC | A rocket launcher, not a place |
| برافو | PER | The word bravo, not a person |
| ايه | ORG | The word yes, not an organisation |
| dawleh | PER | Arabizi for the state, not a person |
| زميره | ORG | A surname tagged PER in other comments |

Most are ordinary words, jokes or Arabizi tagged as names, or one name given different types.

## 5.3 Images

![Image 13: person, tie and chair](outputs/annotated/image13.jpg){width=4.0in}

![Image 16: a wall painting labelled as TV](outputs/annotated/image16.jpg){width=4.5in}

![Image 5: person, truck and car](outputs/annotated/image5.jpg){width=2.3in}

![Image 9: person, tie and cell phone](outputs/annotated/image9.jpg){width=4.5in}

### Classes found

| Class | Detections |
|---|---|
| Person | 11 |
| Tie | 7 |
| Chair | 4 |
| Truck | 3 |
| Tv | 2 |
| Laptop | 1 |
| Car | 1 |
| CellPhone | 1 |
| Refrigerator | 1 |
| Couch | 1 |
| Bus | 1 |

### All retained detections

| Image | Class | Colour | Size | Position | Conf. |
|---|---|---|---|---|---|
| image4.jpg | Person | black | small | center | 0.85 |
| image4.jpg | Tv | blue | medium | center | 0.78 |
| image4.jpg | Laptop | black | small | right | 0.62 |
| image5.jpg | Person | red | large | center | 0.82 |
| image5.jpg | Truck | gray | medium | left | 0.70 |
| image5.jpg | Car | blue | small | right | 0.62 |
| image9.jpg | Person | black | medium | center | 0.92 |
| image9.jpg | Tie | black | small | left | 0.88 |
| image9.jpg | CellPhone | red | small | left | 0.46 |
| image13.jpg | Person | gray | large | center | 0.95 |
| image13.jpg | Tie | brown | small | center | 0.87 |
| image13.jpg | Chair | black | large | left | 0.69 |
| image14.jpg | Person | orange | large | center | 0.94 |
| image14.jpg | Tie | blue | small | center | 0.87 |
| image14.jpg | Refrigerator | gray | medium | left | 0.54 |
| image15.jpg | Person | black | medium | right | 0.93 |
| image15.jpg | Tie | purple | small | left | 0.84 |
| image15.jpg | Chair | black | medium | left | 0.77 |
| image16.jpg | Person | brown | medium | left | 0.91 |
| image16.jpg | Couch | brown | medium | center | 0.76 |
| image16.jpg | Tv | red | small | center | 0.31 |
| image21.jpg | Person | gray | medium | right | 0.93 |
| image21.jpg | Tie | blue | small | center | 0.83 |
| image21.jpg | Truck | red | medium | right | 0.31 |
| image24.jpg | Person | blue | small | center | 0.89 |
| image24.jpg | Chair | black | small | right | 0.64 |
| image24.jpg | Tie | gray | small | center | 0.34 |
| image27.jpg | Person | red | large | center | 0.95 |
| image27.jpg | Truck | gray | small | left | 0.50 |
| image27.jpg | Bus | gray | small | left | 0.32 |
| image28.jpg | Person | blue | medium | right | 0.95 |
| image28.jpg | Tie | blue | small | right | 0.74 |
| image28.jpg | Chair | white | small | left | 0.58 |

People are detected with high confidence. Some other labels are wrong, as listed below. Low-confidence boxes deserve the most caution.




### Detection errors

We checked the doubtful boxes by eye:

| Image | Predicted | What it shows |
|---|---|---|
| image14.jpg | refrigerator (0.54) | A door |
| image16.jpg | tv (0.31) | A wall painting |
| image21.jpg | truck (0.31) | A red cloth |
| image27.jpg | bus (0.32) | A fire engine |
| image5.jpg | truck (0.70) | An SUV |

## 5.4 Speech

| track_id | duration_s | detected_language | model_size | processing_time_s | real_time_factor |
|---|---|---|---|---|---|
| track1 | 295.0 | ar (forced) | small | 169.4 | 0.57 |
| track2 | 72.3 | ar (forced) | small | 14.4 | 0.2 |
| track3 | 172.7 | ar (forced) | small | 47.2 | 0.27 |
| track4 | 151.4 | ar (forced) | small | 57.6 | 0.38 |
| track5 | 248.1 | ar (forced) | small | 117.5 | 0.47 |

A real-time factor below 1 means transcription was faster than the audio itself.

### Beginning of each transcript

**track1:** انا مواطن لبناني اسمي حسن علي الدور نطلب من فخامة الرئيس الجمهورية يقول لي ليش غير رأيك انت برأيك هو غير رأيو يعني كيف يوعود انه المجس العدلي بتتأجل هل تتأجل هل امور الى بعدرس انا عميحك يجاب انا عميحك يجاب اذا الحزب عميحك يجاب ونحن مش عارفين اطلع لنا عشان عشن يحكي عليك نحن متهمينك انك انت تتلبي اوامر من الخارج كما هي منيحك لانو نحن نعرف انه في …

**track2:** نطالب باسم التجمع الشعب الكبير بطرد السفير الأماركي ميشال إيسا من لبنان هذا السفير يحرب على الفتنة ويريد أن يتقاتل الجيش اللبناني مع شعبه ويضغط على السلطة السياسية ويعرض تدخل العدو الإسرائيل لقصف الأحياء اللبنانية والمحتجين فيها دعما لمشروعهم وهو أهان الرئاس الأولى وأساء إليها بألفاظ نابية مباشرة وبشكل غير مباشر وهو يصرح ويتدخل في الشعون اللبنانية بطريقة مخالفة لكل الأعراف دفلماسية نحن نطالب بطرد السفير الأماركي ميشال إيسا فهو …

**track3:** فوان إن معدودة عبر مكبيرات صوت في ضحية الجنبية كانت كفيلة بإشعال أزمة ثلاثية الأبعاد القدرة الإسعابية لمطمر الكوستبرافة غياب البداي الحكمية تحويل ملف النفايات إلى ورقة ضغط سياسيا وميدني من جانب حزب الله أكفيل المطمر أمام شحينات المحملة بنفايات بيروت وبعبدا والحزمية فيما بقيت أبوابه مفتوحة أمام شحينات الضحية والسبب بحسب مصادر إضارة المكاب للجديد أن الموقع لم يعتقدرا على استعاب كميات إضافية وابات مهددا بالإقفال قريبا ما ينذر …

**track4:** من مطار بيروت كان العراقي محمد سلمان جاسم محمد يستعد للعودة إلى العراق يوم السبط لكن رحلته توقفت قبل الإقلاعة فبحسب معلومات الجديد أوقف جهاز أمن المطار الرجل بالتنسيق مع القوة الضربة في شعبة المعلومات بعدما أرسل النائب العام التمييزي القادي أحمد رام الحاج برقية خاصة إلى قائد جهاز أمن المطار فاديكفوري طلب فيها توقيفه من دون ذكر نوع الجرم أو تفاصيله وأكد مصدر أمني للجديد أن برقية الانتر بول …

**track5:** أنت بتقول أنه ستتراجع السلطة اللونانية عن قرارات سلطة يمكن بغير عشخاص هذا كلام بدو يتأرشف ستتراجع تقول أنه ستتراجع السلطة وحكومة عن قرارات قرارتنان أدار قرارات خمسة وسبعة أب وعن لإحالي إلى مجس العدلة سجل عنده أنا مش عبقول أنه ستراجع عن الكل أنا مش عبقول أنه ستجي تقول أنا تراجعت بالمعنى أنه أنا أسقطن لكن يمكن يروحه على تسوي يخدو قرارات جديدة يمكن يقول أمام المصلحة الوطنية وأمام …

### Observed errors

Reading the transcripts shows spelling and word errors. These are our readings of the likely intended words, without a reference transcript.

| Transcribed | Likely intended | Track |
|---|---|---|
| المجس العدلي | المجلس العدلي | track1 |
| موسى سادر | موسى الصدر | track1 |
| جدوة الأعمان | جدول الأعمال | track1 |
| المجلسة عدلي | المجلس العدلي | track1 |
| يحرب على الفتنة | يحرض على الفتنة | track2 |
| الرئاس الأولى | الرئاسة الأولى | track2 |
| دفلماسية | الدبلوماسية | track2 |
| الأماركي | الأميركي | track2 |
| الشعون | الشؤون | track2 |
| فوان إن معدودة | ثوان معدودة | track3 |
| مكبيرات صوت | مكبرات صوت | track3 |
| شحينات | شاحنات | track3 |
| لم يعتقدرا على | لم يعد قادرا على | track3 |
| تضفق | تدفق | track3 |
| القدرة الإسعابية | القدرة الاستيعابية | track3 |
| إضارة المكاب | إدارة المكب | track3 |
| استعاب | استيعاب | track3 |
| المتروحة | المطروحة | track3 |
| ولو جسيان | ولوجستياً | track3 |
| تجذبات | تجاذبات | track3 |
| السبط | السبت | track4 |
| الإقلاعة | الإقلاع | track4 |
| السرطات البحرينية | السلطات البحرينية | track4 |
| صحبت منه | سحبت منه | track4 |
| القادي | القاضي | track4 |
| سفاره | سفر | track4 |
| السلوطات | السلطات | track4 |
| وقحسن الشئير | اللواء حسن شقير | track4 |
| السلطة اللونانية | السلطة اللبنانية | track5 |
| موزين القوة | موازين القوة | track5 |
| تنفيزية | تنفيذية | track5 |
| تفاود | تفاوض | track5 |
| أباما | أوباما | track5 |
| النوبب | النواب | track5 |

Tracks 2 and 4 read most clearly. Track 3 is understandable but has more broken phrases, and the conversational audio (tracks 1 and 5) is the hardest to follow. The errors are mainly letters replaced or dropped, broken words, and wrong names of people and places. The number of examples per track is not an error rate: mistakes are easier to identify in clear speech.

## 5.5 Bonus: analysis of the transcripts

The transcripts were split into chunks of 100 words and analysed with the same text models. Of 20 chunks, 17 were labelled negative and 3 neutral. Errors from Whisper carry into this step.

## 5.6 Bonus: comparing two sentiment models

The dialect model was compared with `camelbert-msa-sentiment` on the same 1451 comments. They agree on 75.7% of them, with Cohen's kappa 0.555 (moderate agreement). This measures agreement, not accuracy.

![Predictions of the two sentiment models](outputs/figures/model_comparison.png){width=4.8in}

| Dialect \ MSA | negative | neutral | positive |
|---|---|---|---|
| negative | 746 | 52 | 85 |
| neutral | 74 | 85 | 55 |
| positive | 63 | 23 | 268 |

### Sample disagreements

| Comment | Dialect model | MSA model |
|---|---|---|
| باحضان الملائكة و القديسين 🙏 | negative | positive |
| نعيم قاسم بدو يصير في متلو بوكرا 😂😂 | negative | positive |
| متل عنا بعووا عبعضن 😂😂 | positive | negative |
| هه يلي مخترعها حربوق كيف جامع السيد مع الصورة مش معقول | neutral | negative |
| واحد قلها اضحك و خوذ 10 د 😂 | neutral | positive |
| اسالوا معلم التلحيم اللي لحم بوابة العنبر رقم ١٣ عالمرفا | neutral | negative |

## 5.7 Demo

`streamlit run app.py` shows the text results, annotated images, audio with transcripts, the model comparison and a box to test a new comment.

# 6. Limitations

- There is no manual gold set, so quality is judged by inspection only.
- The data comes from a single news page and 37 posts, so it does not represent Lebanese social media in general.
- Sarcasm, dialect and Arabizi are difficult for the text models.
- YOLO only knows the general COCO classes, so flags or microphones are not recognised as such.
- Colour is computed on the whole box, background included.
- Whisper small makes errors on dialect and on conversational audio.
- Anonymisation of names inside comments may be incomplete.
- A few comments were redacted after the models had run; their labels come from the text before redaction.

# 7. Conclusion and future work

The pipeline collects the three modalities and produces structured results with specialised models that run locally. The next steps would be to label a sample by hand to measure accuracy, try a larger Whisper model, fine-tune sentiment on Lebanese dialect and merge the different forms of the same person.

# 8. Contributions

| Member | Contribution |
|---|---|
| Reem Rhayem (10659) | Data acquisition with Apify (comments, images, audio), cleaning and anonymisation, image task (YOLO, attributes, Python classes) |
| Rana Elhajj (10681) | Text task (Arabic BERT (CAMeLBERT) sentiment and NER), speech task (Whisper), model comparison and Streamlit demo |

Both members worked together on the Git repository, checking the results, the report and the presentation.

# 9. AI assistance

AI assistants (Claude) were used to help write code and documentation, including this report.

# References

- CAMeL-Lab sentiment models and hatmimoha/arabic-ner, Hugging Face Hub.
- Ultralytics YOLO11.
- faster-whisper, an implementation of OpenAI Whisper.
- Apify actors for Facebook comments and posts.
