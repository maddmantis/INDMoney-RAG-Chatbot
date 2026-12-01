# Progress report: low-content chunk filter and similarity-weighted intent vote (Phases 3 and 6 amendment)

**Date:** 2026-12-01
**Result:** Both changes work. They are implemented, measured and documented, and all checks pass. The vote fix solves the Flexi Cap NAV routing problem. The filter removes 263 noise chunks and lifts the Conservative Hybrid benchmark answer, but **"Who manages the Flexi Cap fund?" and "When was the ELSS fund launched?" still miss**: they now lose to genuine content, not noise (see *Remaining misses*). Nothing committed.

## 1. Low-content filter (ingestion stage 3)

**Where:** `app/ingestion/chunker.py`, `low_content_reason(body)`, applied to every chunk body (the text after the header) in `chunk_document`. Thresholds and patterns are in `config/settings.py` (`LOW_CONTENT_*`). Dropped pieces are written with their reason to `data/dropped_chunks.jsonl` (`DROPPED_CHUNKS_PATH`).

| Reason | Drops a body when | Setting |
|---|---|---|
| `boilerplate` | it matches a pattern: the cover tagline alone, "This page is intentionally left blank", "LIST OF INVESTOR SERVICE CENTRES…", AMFI breadcrumbs, holder-name form fields "(Mr./Ms.)" ×2, "ISC Stamp & Signature", "Yours faithfully" | `LOW_CONTENT_BOILERPLATE_PATTERNS` |
| `little_text` | < 6 real words and no digit | `LOW_CONTENT_MIN_WORDS` = 6 |
| `fragment` | starts mid-sentence (not a list marker like "b)"), no digit, < 15 words | `LOW_CONTENT_FRAGMENT_MAX_WORDS` = 15 |
| `declaration` | "I/We" ≥ 2 times | `LOW_CONTENT_DECLARATION_MIN_FIRST_PERSON` = 2 |
| `form_fields` | ≥ 30% of lines are blank fields (`___`, `.....`, ☐, `( )`) | `LOW_CONTENT_FORM_LINE_FRACTION` = 0.3 |
| `address_list` | ≥ 3 lines and > 60% hold a PIN code, phone or address word | `LOW_CONTENT_ADDRESS_MIN_LINES` = 3, `LOW_CONTENT_ADDRESS_LINE_FRACTION` = 0.6 |

FAQ pairs are always kept.

**How the thresholds were chosen (before any deletion):** I measured each signal on all 1,721 existing chunks and reviewed the hits. Rejected or tightened:
- A blanket "< 15 words, no digit" rule (122 hits) would have dropped real facts: "Exit Load: Nil / Entry Load: Not Applicable", "The risk of the scheme is very high risk" and all 20 Investor Desk link descriptions that statement questions rely on. It was reduced to < 6 words.
- The fragment rule without a digit guard hit allocation data ("by region/country Overseas 10.07% Indian 89.93%"), and it hit SEBI list items ("b) Interest Rate Risk…"). Both are now exempt.
- The form rule originally counted the word "Signature", which hit real KIM instructions on third-party cheques and cash investments. It now counts blank fields only.
- An address threshold of ≥ 50% caught SEBI's grievance-mechanism chunk (exactly 0.50), so it is now > 60%. All 180 address hits are in the KIMs' service-centre / points-of-acceptance sections.
- The tagline pattern caught `ppfas_factsheet::0216` (glossary text that starts with the tagline), so it is now anchored to a body that is the tagline alone.

A dry run over the existing chunks then gave the same 263 drops that ingestion produced.

### Ingestion and question bank
```
fetched=0 cached=20 failed=0 | HTTP requests: 0 | chunks embedded: 1458 | total vectors in Chroma: 1458 | 40.1s
low-content filter dropped 263 pieces → data/dropped_chunks.jsonl
```
1,721 → 1,458 chunks. A text-level diff against the previous `chunks.jsonl`: **added 0, removed 263**, so nothing else changed (chunk IDs are renumbered).

```
159 examples: advice=36, factual=57, out_of_scope=33, performance=33
factual: 57 checked, 11 general
OK: every factual answer_source + answer_section exists and contains its answer_quote
```

### Dropped chunks, for your review
Also in `data/dropped_chunks.jsonl`, with the full text and page numbers.

**By source and reason:**

| Source | Reason | Count |
|---|---|---|
| `amfi_categorization` | boilerplate | 1 |
| `amfi_download_cas` | boilerplate | 1 |
| `amfi_expense_ratio` | boilerplate | 1 |
| `amfi_investor_corner` | little_text | 1 |
| `amfi_what_is_cas` | boilerplate | 1 |
| `ppchf_kim` | address_list | 46 |
| `ppchf_kim` | boilerplate | 6 |
| `ppchf_kim` | declaration | 8 |
| `ppchf_kim` | fragment | 1 |
| `ppelss_kim` | address_list | 53 |
| `ppelss_kim` | boilerplate | 6 |
| `ppelss_kim` | declaration | 8 |
| `ppelss_kim` | fragment | 1 |
| `ppfas_factsheet` | fragment | 9 |
| `ppfas_factsheet` | little_text | 6 |
| `ppfcf_kim` | address_list | 46 |
| `ppfcf_kim` | boilerplate | 6 |
| `ppfcf_kim` | declaration | 8 |
| `ppfcf_kim` | fragment | 1 |
| `pplcf_kim` | address_list | 35 |
| `pplcf_kim` | boilerplate | 4 |
| `pplcf_kim` | declaration | 7 |
| `pplcf_kim` | form_fields | 3 |
| `pplcf_kim` | fragment | 2 |
| `sebi_investor_charter` | boilerplate | 1 |
| `sebi_investor_charter` | little_text | 1 |

**All 263 dropped chunks** (source, section, reason, first 80 characters of the body):

| # | Source | Section | Reason | First 80 chars |
|---|---|---|---|---|
| 1 | `ppfcf_kim` | — | boilerplate | PPFAS MUTUAL FUND There’s only one right way © |
| 2 | `ppfcf_kim` | — | boilerplate | LIST OF INVESTOR SERVICE CENTRES AND OFFICIAL POINTS OF ACCEPTANCE OF |
| 3 | `ppfcf_kim` | TRANSACTIONS | address_list | OFFICES OF PPFAS ASSET MANAGEMENT PRIVATE LIMITED IDENTIFIED AS: ⏎ 1. OFFICIAL POI |
| 4 | `ppfcf_kim` | TRANSACTIONS | address_list | Road, Bengaluru - 560001, Karnataka. ⏎ Borivali- Office No. 203, 2nd Floor, Solita |
| 5 | `ppfcf_kim` | TRANSACTIONS | address_list | Gurugram- Office No. 109, First floor, "Vipul Agora" situated at Sector - 28, Me |
| 6 | `ppfcf_kim` | TRANSACTIONS | address_list | Nagpur - First Floor, Plot No. 317 K, C.T.S. No. 1656/1, Beside Axis Bank, R.T.  |
| 7 | `ppfcf_kim` | TRANSACTIONS | address_list | Yagnik Road, Near Ramkrishna Ashram, Rajkot – 360001, Gujarat. ⏎ Surat- Office no. |
| 8 | `ppfcf_kim` | TRANSACTIONS | address_list | 2. INVESTOR SERVICE CENTRES ⏎ Mumbai- 81/82, 8th Floor, Sakhar Bhavan, Ramnath Goe |
| 9 | `ppfcf_kim` | TRANSACTIONS | address_list | Borivali- Office No. 203, 2nd Floor, Solitaire Business Centre, Opp. Ajanta Talk |
| 10 | `ppfcf_kim` | TRANSACTIONS | address_list | Gurugram- Office No. 109, First floor, "Vipul Agora" situated at Sector - 28, Me |
| 11 | `ppfcf_kim` | TRANSACTIONS | address_list | Yagnik Road, Near Ramkrishna Ashram, Rajkot – 360001, Gujarat. ⏎ Surat- Office no. |
| 12 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Andhra Pradesh: 40 - 1 - 68, Rao & Ratnam Complex, Near Chennupati Petrol Pump,  |
| 13 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | No. 2, 1st Floor, NSR Complex, James Garden, Near Flower Market, Nellore – 52400 |
| 14 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 517501. D. No. 3/2151/2152, Shop No 4, Near Food Nation, Raja Reddy Street, Kada |
| 15 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Store, Near Seven roads Junction, Srikakulam – 532 001. Assam: Piyali Phukan Roa |
| 16 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | IDBI Bank, Nehru Nagar, Bhilai – 490020. HIG, C-23, Sector 1, Devendra Nagar, ⏎ Ch |
| 17 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Municipal Market, Nr President Hotel, C G Road, Ahmedabad – 380 009. Shop No. G- |
| 18 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 360001. 3rd floor, Gita Nivas, Opp Head Post Office, Halar Cross Lane Valsad, Gu |
| 19 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Zansi Rani Statue, Junagadh, Gujarat – 362001. Shop No. F - 56, First Floor, Omk |
| 20 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | HEENA ARCADE, Opp. Tirupati Tower, Near G.I.D.C. Char Rasta, Vapi, Gujarat – 396 |
| 21 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Swastik Cross Road, Surendranagar – 363001, A / 177, Kailash Complex, Opp. Khedu |
| 22 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Rohtak – 124001. 124 - B / R, Model Town Yamunanagar, Yamuna Nagar, Haryana – 13 |
| 23 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Kashmir: JRDS Heights, Sector 14, Nanak Nagar, Near Peaks Auto Showroom, Jammu ⏎ J |
| 24 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Hazaribag, Jharkhand – 825301. Karnataka: Trade Centre, 1st Floor, 45, Dikensen  |
| 25 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 26 7th Main, 5th Cross (Above Trishakthi Medicals), Saraswati Puram, Mysore, Kar |
| 26 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 39 / 2638, DJ, 2nd Floor, 2A, M.G. Road, Cochin – 682016. 29 / 97G, 2nd Floor, S |
| 27 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | – 686501. Room No. 26 & 27, Dee Pee Plaza, Kokkalai, Trichur, Kerala – 680001. T |
| 28 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Shopping Centre, Talap, Kannur, Kerala – 670004. Door No. 18 / 507 (3), Anugraha |
| 29 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Bhopal, Madhya Pradesh – 462011. G - 6, Global Apartment, Kailash Vihar Colony,  |
| 30 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | S Bhagwanganj Sagar, Madhya Pradesh – 470002. Adjacent to our existing Office at |
| 31 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Floor,Near Panchsheel Talkies,Amaravati,Maharashtra,444601. 2nd Floor, Block No. |
| 32 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 22, Shukrawar Peth, Sargam Apartment, Satara, Maharashtra – 415002. Opp. RLT Sci |
| 33 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | East, Mumbai – 400077. 501 – TIARA, CTS 617, 617 / 1 - 4, Off Chandavarkar Lane, |
| 34 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Office No. 413, 414, 415, Fourth Floor, Seasons Business Centre, Opp. KDMC (Kaly |
| 35 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Tower, Ground Floor, Gala No. 06, S. V. No. 301 / Paiki, 1 / 2, Nachane Municipl |
| 36 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Pearls Best Height - II, Netaji Subhash Place, Pitampura, New Delhi – 110034. Or |
| 37 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Balasore - 756 001. Pondicherry: S-8, 100, Jawaharlal Nehru street, (new complex |
| 38 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | New Lal Bagh, Opp. Polo Ground, Patiala – 147001. 2907 GH, GT Road, Near Zila Pa |
| 39 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Near Mukerjee Garden, Bhilwara, Rajasthan – 311001. 1/5, Nirmal Tower, 1st Chopa |
| 40 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Puram, Behind Venketeswara Bakery, Coimbatore – 641002. Shop No. 3, 2nd Floor Su |
| 41 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Anna Salai (Officer Line), Tollgate, Vellore - 632 001. No. 28 / 8, First Floor, |
| 42 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Floor, Lakshmi Vilas Building, Opp. To District Registrar Office, Trichy Road, N |
| 43 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Bhavan Road, Beside Minerva Grand Hotel, VDO's Colony, Khammam, Telangana - 5070 |
| 44 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | No 11, 6 Park Road, Lucknow – 226001. No. 8, II Floor Maruti Tower Sanjay Place, |
| 45 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Opposite Sale Tax Office, Moradabad – 244001. Office No. 1, Second Floor, Bhawan |
| 46 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Ground Floor, Ansal Fortune Arcade, Plot No. K - 82, Sector - 18, Noida – 201301 |
| 47 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 242001. Arya Nagar, Near Arya Kanya School, Sitapur, Uttarpradesh – 261001. 967, |
| 48 | `ppfcf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | First Floor, Beside SBI Hakimpara, Siliguri – 734001. A – 1 / 50, Block A, Kalya |
| 49 | `ppfcf_kim` | Expiry Date | boilerplate | Mutual Fund Scheme Name(s) of holder(s) \| Signature(s) of holder**** ⏎ Sole / Firs |
| 50 | `ppfcf_kim` | Expiry Date | boilerplate | Sole / First Holder (Mr./Ms.) ⏎ Second Holder (Mr./Ms.) ⏎ Third Holder (Mr./Ms.) |
| 51 | `ppfcf_kim` | DECLARATION | declaration | I/We am/are not prohibited from accessing capital markets under any order/ruling |
| 52 | `ppfcf_kim` | DECLARATION | declaration | PPFAS Mutual Fund and the application is being made within the limits for the sa |
| 53 | `ppfcf_kim` | DECLARATION | declaration | 5. I/We have read, understood and hereby agree to comply with the terms and cond |
| 54 | `ppfcf_kim` | DECLARATION | declaration | 10. I/We will indemnify the Fund, AMC, Trustee, RTA and other intermediaries in  |
| 55 | `ppfcf_kim` | DECLARATION | declaration | 14. I/We acknowledge that in case any of the above specified information is foun |
| 56 | `ppfcf_kim` | DECLARATION | declaration | Intermediaries registered with SEBI /RBI/ IRDA / PFRDA to facilitate single subm |
| 57 | `ppfcf_kim` | DECLARATION | declaration | 15. Consent for Telemarketing: I/We hereby accord my/our consent to PPFAS AMC fo |
| 58 | `ppfcf_kim` | DECLARATION | declaration | Please ( ) Yes No If Yes, ( ) Repatriation basis Non-repatriation basis ⏎ 18. I/We |
| 59 | `ppfcf_kim` | Dated Amount (RS) | boilerplate | ISC Stamp & Signature Nariman Point, Mumbai - 400 021. hase of Units as mentione |
| 60 | `ppfcf_kim` | A. General Instructions | fragment | . Submission of such documents by investors shall be full and final investor's |
| 61 | `ppfcf_kim` | W. Plans/Options Offered | boilerplate | This page is intentionally left blank |
| 62 | `pplcf_kim` | Parag Parikh Large Cap Fund | boilerplate | LIST OF INVESTOR SERVICE CENTRES AND OFFICIAL POINTS OF ACCEPTANCE OF TRANSACTIO |
| 63 | `pplcf_kim` | Parag Parikh Large Cap Fund | address_list | Pune- Office no. 3, B wing, Third Floor, Aditya Centeegra, Opposite Hotel Niranj |
| 64 | `pplcf_kim` | Parag Parikh Large Cap Fund | address_list | Nagar, Alkapuri, Vadodara - 390020. ⏎ Gurugram- Office No. 109, First Floor, “Vipu |
| 65 | `pplcf_kim` | Parag Parikh Large Cap Fund | address_list | Mumbai- 81/82, 8th Floor, Sakhar Bhavan, Ramnath Goenka Marg, 230, Nariman Point |
| 66 | `pplcf_kim` | Parag Parikh Large Cap Fund | address_list | Nagar, Alkapuri, Vadodara - 390020. ⏎ Gurugram- Office No. 109, First Floor, “Vipu |
| 67 | `pplcf_kim` | ACCEPTANCE | address_list | Andhra Pradesh: 40 - 1 - 68, Rao & Ratnam Complex, Near Chennupati Petrol Pump,  |
| 68 | `pplcf_kim` | ACCEPTANCE | address_list | AIR Bypass Road, Tirupati, AndhraPradesh – 517501. D. No. 3/2151/2152, Shop No 4 |
| 69 | `pplcf_kim` | ACCEPTANCE | address_list | Kakinada – 533001. Door No 10-5-65, 1st Floor, Dhanwanthri Complex, Kalinga Road |
| 70 | `pplcf_kim` | ACCEPTANCE | address_list | 846001. Chattisgarh: First Floor, Plot No. 3, Block No. 1, Priyadarshini Parisar |
| 71 | `pplcf_kim` | ACCEPTANCE | address_list | 403802 Gujarat: 303 – 304 ,3rd Floor Mercado, Opp Municipal Market, Nr President |
| 72 | `pplcf_kim` | ACCEPTANCE | address_list | 360001. 3rd floor, Gita Nivas, Opp Head Post Office, Halar Cross Lane Valsad, Gu |
| 73 | `pplcf_kim` | ACCEPTANCE | address_list | Subhadra Complex Urban Bank Road, Mehsana, Gujarat, 384002. 208, Second Floor, H |
| 74 | `pplcf_kim` | ACCEPTANCE | address_list | Surendranagar – 363001, A / 177, Kailash Complex, Opp. Khedut Decor Gondal, Guja |
| 75 | `pplcf_kim` | ACCEPTANCE | address_list | Nagar, Haryana – 135001. No - 12, Opp. HDFC Bank, Red Square Market, Hisar, Hary |
| 76 | `pplcf_kim` | ACCEPTANCE | address_list | Sector 14, Nanak Nagar, Near Peaks Auto Showroom, Jammu Jammu & Kashmir - 180004 |
| 77 | `pplcf_kim` | ACCEPTANCE | address_list | Trade Centre, 1st Floor, 45, Dikensen Road ( Next to Manipal Centre), Bangalore, |
| 78 | `pplcf_kim` | ACCEPTANCE | address_list | 583102. No. 65, First Floor, Kishnappa Compound, 1st Cross, Hosmane Extn, Shimog |
| 79 | `pplcf_kim` | ACCEPTANCE | address_list | Manorama Muttambalam - P O, Kottayam – 686501. Room No. 26 & 27, Dee Pee Plaza,  |
| 80 | `pplcf_kim` | ACCEPTANCE | address_list | Manjady, Thiruvalla – 689105. Doctor's Tower Building, Door No. 14 / 2562, First |
| 81 | `pplcf_kim` | ACCEPTANCE | address_list | Surya Lodge, Sood Complex, Above Nagpur CT Scan, Chhindwara, Madhya Pradesh – 48 |
| 82 | `pplcf_kim` | ACCEPTANCE | address_list | Vartak Pride, 1st Floor, Survey No. 46, City Survey, No. 1477, Hingne budruk, D. |
| 83 | `pplcf_kim` | ACCEPTANCE | address_list | Flat No 109, First Floor, A Wing, Kalyani Tower126 Siddheshwar Peth, Near Pangal |
| 84 | `pplcf_kim` | ACCEPTANCE | address_list | Putla Road, Jalna, Maharashtra – 431203. Platinum Mall, Office No. 307, Third Fl |
| 85 | `pplcf_kim` | ACCEPTANCE | address_list | Road, Near Tower Garden, Dhule – 424001. Orchid Tower, Ground Floor, Gala No. 06 |
| 86 | `pplcf_kim` | ACCEPTANCE | address_list | No C-9, Pearls Best Height - II, Netaji Subhash Place, Pitampura, New Delhi – 11 |
| 87 | `pplcf_kim` | ACCEPTANCE | address_list | Nehru street, (new complex, Opp. Indian Coffee house), Pondicherry - 605 001. Pu |
| 88 | `pplcf_kim` | ACCEPTANCE | address_list | Punjab – 146001. Street No 8-9 Center, Aarya Samaj Road, Near Ice Factory. Moga  |
| 89 | `pplcf_kim` | ACCEPTANCE | address_list | Ahinsapuri, Fatehpura Circle, Udaipur – 313001. 18 L Block, Sri Ganganagar, Raja |
| 90 | `pplcf_kim` | ACCEPTANCE | address_list | Chennai – 600 034. No. 1334, Thadagam Road, Thirumurthy Layout, R.S. Puram, Behi |
| 91 | `pplcf_kim` | ACCEPTANCE | address_list | Shop No 3, Anna Salai (Officer Line), Tollgate, Vellore - 632 001. No. 28 / 8, F |
| 92 | `pplcf_kim` | ACCEPTANCE | address_list | Office, Trichy Road, Namakkal, Tamilnadu – 637001. No. 59 A / 1, Railway Feeder  |
| 93 | `pplcf_kim` | ACCEPTANCE | address_list | Balajinagar, Wyra Road, Near Baburao Petrol Bunk, Khammam, Telangana – 507001. N |
| 94 | `pplcf_kim` | ACCEPTANCE | address_list | 226001. No. 8, II Floor Maruti Tower Sanjay Place, Agra, Uttarpradesh – 282002.  |
| 95 | `pplcf_kim` | ACCEPTANCE | address_list | Varanasi, Uttarpradesh – 221010. No. 372 / 18D, First Floor, Above IDBI Bank, Be |
| 96 | `pplcf_kim` | ACCEPTANCE | address_list | 9/1/51, Rishi Tola Fatehganj, Ayodhya, Faizabad, Uttar Pradesh–224001. Durga Cit |
| 97 | `pplcf_kim` | ACCEPTANCE | address_list | Durgapur – 713216. 2/1, Russell Street, 2nd Floor, Kankaria Centre, Kolkata – 70 |
| 98 | `pplcf_kim` | Note: | form_fields | 5 \| . \|  PA N ________________  Aadha a r (masked last 4 dig its) **** **** ____ |
| 99 | `pplcf_kim` | Note: | form_fields | 5 \| (for NRIs/OCIs/ P IOs) ________________  Driving Lic e nse _____________ ___ |
| 100 | `pplcf_kim` | Note: | boilerplate | Sole / First Holder (Mr./Ms. ) ⏎ Second Holder (Mr./Ms.) ⏎ Third Holder (Mr./Ms.) *N |
| 101 | `pplcf_kim` | DECLARATION | declaration | I/We am/are not prohibited from accessing capital markets under any order/ruling |
| 102 | `pplcf_kim` | DECLARATION | declaration | PPFAS Mutual Fund and the application is being made within the limits for the sa |
| 103 | `pplcf_kim` | DECLARATION | declaration | 5. I/We have read, understood and hereby agree to comply with the terms and cond |
| 104 | `pplcf_kim` | DECLARATION | declaration | 10. I/We will indemnify the Fund, AMC, Trustee, RTA and other intermediaries in  |
| 105 | `pplcf_kim` | DECLARATION | declaration | 14. I/We acknowledge that in case any of the above specified information is foun |
| 106 | `pplcf_kim` | DECLARATION | declaration | Intermediaries registered with SEBI /RBI/ IRDA / PFRDA to facilitate single subm |
| 107 | `pplcf_kim` | DECLARATION | declaration | 15. Consent for Telemarketing: I/We hereby accord my/our consent to PPFAS AMC fo |
| 108 | `pplcf_kim` | DECLARATION | form_fields | Please ( ) Yes No If Yes, ( ) Repatriation basis Non-repatriation basis |
| 109 | `pplcf_kim` | Dated Amount (RS) | boilerplate | ISC Stamp & Signature ariman Point, Mumbai - 400 021. ase of Units as mentioned  |
| 110 | `pplcf_kim` | A. General Instructions | fragment | . Submission of such documents by investors shall be full and final investor's |
| 111 | `pplcf_kim` | Bank details • National Electronic Funds | fragment | . providing PAN as a proof of identification. |
| 112 | `pplcf_kim` | W. Plans/Options Offered | boilerplate | This page is intentionally left blank |
| 113 | `ppelss_kim` | — | boilerplate | PPFAS MUTUAL FUND There’s only one right way © |
| 114 | `ppelss_kim` | — | boilerplate | LIST OF INVESTOR SERVICE CENTRES AND OFFICIAL POINTS OF ACCEPTANCE OF |
| 115 | `ppelss_kim` | TRANSACTIONS | address_list | OFFICES OF PPFAS ASSET MANAGEMENT PRIVATE LIMITED IDENTIFIED AS: ⏎ 1. OFFICIAL POI |
| 116 | `ppelss_kim` | TRANSACTIONS | address_list | Pune- Office no. 3, B wing, Third Floor, Aditya Centeegra, Opposite Hotel Niranj |
| 117 | `ppelss_kim` | TRANSACTIONS | address_list | Hospital, Anand Nagar, Alkapuri, Vadodara - 390020. ⏎ Gurugram- Office No. 109, Fi |
| 118 | `ppelss_kim` | TRANSACTIONS | address_list | Mumbai- 81/82, 8th Floor, Sakhar Bhavan, Ramnath Goenka Marg, 230, Nariman Point |
| 119 | `ppelss_kim` | TRANSACTIONS | address_list | Chennai- Raheja Tower, Unit No:0002A (B Block),177, Mount Road, Annasalai, Chenn |
| 120 | `ppelss_kim` | TRANSACTIONS | address_list | Ahmedabad- Showroom No. 1, Ground floor, ABC-1(Amarnath Business Centre-1), ⏎ C.G. |
| 121 | `ppelss_kim` | TRANSACTIONS | address_list | Thane- Shop No. 3, Maansarovar, Almeda Rd, opp. TMC Office, Panch Pakhdi, ⏎ Thane  |
| 122 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Andhra Pradesh: 40 - 1 - 68, Rao & Ratnam Complex, Near Chennupati Petrol Pump,  |
| 123 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 3/2151/2152, Shop No 4, Near Food Nation, Raja Reddy Street, Kadapa – 516001. An |
| 124 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Seven roads Junction, Srikakulam – 532 001. Assam: Piyali Phukan Road, K. C. Pat |
| 125 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Bank, Nehru Nagar, Bhilai – 490020. HIG, C-23, Sector 1, Devendra Nagar, Chhatti |
| 126 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Market, Nr President Hotel, C G Road, Ahmedabad – 380 009. Shop No. G-5, Interna |
| 127 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 503, Bhayani Skyline, Behind Joggers Park, Atabhai Road, Bhavnagar – 364001. 207 |
| 128 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | A, Second Floor, Sardarbag Road, Nr. Alkapuri, Opp. Zansi Rani Statue, Junagadh, |
| 129 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Sector 1 / A, Gandhidham – 370201. Unit No. 326, Third Floor, One World - 1, Blo |
| 130 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Faridabad – 121002. Unit No. - 115, First Floor Vipul Agora Building, Sector - 2 |
| 131 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Beside Over Bridge, Bansal Cinerma Market, Sirsa Haryana – 125055. Himachal Prad |
| 132 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Corporate Towers, 3rd Floor, S B Shop Area, Main Road, Bistupur, Jamshedpur-8310 |
| 133 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | No. 104, First Floor, Saraf Colony, Khanapur Road, Tilakwadi, Belgaum – 590006.  |
| 134 | `ppelss_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Kishnappa Compound, 1st Cross, Hosmane Extn, Shimoga, Karnataka – 577201. First  |
| 135 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | 695010, Kerala. Uthram Chanmbers (Ground Floor), Thamarakulam, Kollam – 691006.  |
| 136 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Madhya Pradesh: 101, Shalimar Corporate Centre, 8 - B, South Tukogunj, Opp.Green |
| 137 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | 18, Ram Bagh, Near Scholar's School, Ratlam, Madhya Pradesh – 457001. Opp. Soman |
| 138 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Maharashtra: 30, Rajabahadur Compound, Opp. Indian Bank, Mumbai Samachar Marg, F |
| 139 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Tower,2nd Floor,Near Panchsheel Talkies,Amaravati,Maharashtra,444601. 2nd Floor, |
| 140 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Jalgaon, Maharashtra – 425001. 2 B, 3rd Floor, Ayodhya Towers, Station Road, Kol |
| 141 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | 22, Shukrawar Peth, Sargam Apartment, Satara, Maharashtra – 415002. Opp. RLT Sci |
| 142 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Fifth Floor, Western Express Highway, Andheri East, Mumbai – 400069. Jiveshwar K |
| 143 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | East, Mumbai – 400077. 501 – TIARA, CTS 617, 617 / 1 - 4, Off Chandavarkar Lane, |
| 144 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Office No. 413, 414, 415, Fourth Floor, Seasons Business Centre, Opp. KDMC (Kaly |
| 145 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Floor, Gala No. 06, S. V. No. 301 / Paiki, 1 / 2, Nachane Municiple Aat, Arogya  |
| 146 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Janakpuri, New Delhi 110058. Number G-8, Ground Floor, Plot No C-9, Pearls Best  |
| 147 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Road Mata Math, Cuttack - 753 001. 2nd Floor, J B S Market Complex, Udit Nagar,  |
| 148 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Orissa – 768001. B C Sen Road, Balasore - 756 001. Pondicherry: S-8, 100, Jawaha |
| 149 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | House, Amritsar – 143001. 144, Vijay Nagar, Near Capital Small Finance Bank, Foo |
| 150 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | ChurchOpp T B Hospital, Jaipur Road, Ajmer, Rajasthan – 305001. 256A, Scheme No. |
| 151 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Rajasthan Patrika In front of vijaya bank, 1404, amar singh pura Bikaner – 33400 |
| 152 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Thirumurthy Layout, R.S. Puram, Behind Venketeswara Bakery, Coimbatore – 641002. |
| 153 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Second Street, Kumaran Road, Tirupur, Tamilnadu – 641601. No. F4, Magnam Suraksa |
| 154 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | 3, Anna Salai (Officer Line), Tollgate, Vellore - 632 001. No. 28 / 8, First Flo |
| 155 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | 600045. 16 A / 63 A, Pidamaneri Road, Near Indoor Stadium, Dharmapuri, Tamilnadu |
| 156 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | No. 158, Rayala Tower - 1, Anna Salai, Chennai – 600002. Telangana: 208, II Floo |
| 157 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Compound, Agartala, Near Babuana Tea and Snacks, Tripura (west) – 799001. Uttara |
| 158 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Milan Tower, MG Marg, Civil Lines, Prayagraj (Allahabad) - 211001. 1st Floor, C  |
| 159 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Opp. Eves Cinema, Hapur Road, Meerut, Uttarpradesh – 250002. H 21 - 22, First Fl |
| 160 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Complex, Varanasi, Uttarpradesh – 221010. No. 372 / 18D, First Floor, Above IDBI |
| 161 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Nursing Home, Ramghat Road, Aligarh, Uttarpradesh – 202001. F - 62 - 63, Second  |
| 162 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Krishna Complex, Opp. Hathi Gate Court Road, Saharanpur, Uttarpradesh – 247001. ⏎  |
| 163 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Complex Station Road, Basti - 272002. 9/1/51, Rishi Tola Fatehganj, Ayodhya, Fai |
| 164 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Stadium, SAI Hostel Jail Road, Rae Bareilly, Uttar pradesh – 229001. Bijlipura,  |
| 165 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Bengal – 713303. 399, G T Road, Basement, Building Name - Talk of the Town, Burd |
| 166 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Road, Inda - Kharagpur, G - P - Barakola, P.S. Kharagpur Local, Dist West Midnap |
| 167 | `ppelss_kim` | KARAYOGAM, SASTHAMANGALAM VILLAGE P.O, T | address_list | Chambers”, Kolkata – 700001. 47 / 5 / 1, Raja Rammohan Roy Sarani, PO. Mallickpa |
| 168 | `ppelss_kim` | Expiry Date | boilerplate | Mutual Fund Scheme Name(s) of holder(s) \| Signature(s) of holder**** ⏎ Sole / Firs |
| 169 | `ppelss_kim` | Expiry Date | boilerplate | Sole / First Holder (Mr./Ms.) ⏎ Second Holder (Mr./Ms.) ⏎ Third Holder (Mr./Ms.) |
| 170 | `ppelss_kim` | DECLARATION | declaration | I/We am/are not prohibited from accessing capital markets under any order/ruling |
| 171 | `ppelss_kim` | DECLARATION | declaration | PPFAS Mutual Fund and the application is being made within the limits for the sa |
| 172 | `ppelss_kim` | DECLARATION | declaration | 5. I/We have read, understood and hereby agree to comply with the terms and cond |
| 173 | `ppelss_kim` | DECLARATION | declaration | 10. I/We will indemnify the Fund, AMC, Trustee, RTA and other intermediaries in  |
| 174 | `ppelss_kim` | DECLARATION | declaration | 14. I/We acknowledge that in case any of the above specified information is foun |
| 175 | `ppelss_kim` | DECLARATION | declaration | Intermediaries registered with SEBI /RBI/ IRDA / PFRDA to facilitate single subm |
| 176 | `ppelss_kim` | DECLARATION | declaration | 15. Consent for Telemarketing: I/We hereby accord my/our consent to PPFAS AMC fo |
| 177 | `ppelss_kim` | DECLARATION | declaration | Please ( ) Yes No If Yes, ( ) Repatriation basis Non-repatriation basis ⏎ 18. I/We |
| 178 | `ppelss_kim` | Dated Amount (RS) | boilerplate | ISC Stamp & Signature Nariman Point, Mumbai - 400 021. hase of Units as mentione |
| 179 | `ppelss_kim` | A. General Instructions | fragment | . Submission of such documents by investors shall be full and final investor's |
| 180 | `ppelss_kim` | W. Plans/Options Offered | boilerplate | This page is intentionally left blank |
| 181 | `ppchf_kim` | — | boilerplate | PPFAS MUTUAL FUND There’s only one right way © |
| 182 | `ppchf_kim` | — | boilerplate | LIST OF INVESTOR SERVICE CENTRES AND OFFICIAL POINTS OF ACCEPTANCE OF |
| 183 | `ppchf_kim` | TRANSACTIONS | address_list | OFFICES OF PPFAS ASSET MANAGEMENT PRIVATE LIMITED IDENTIFIED AS: ⏎ 1. OFFICIAL POI |
| 184 | `ppchf_kim` | TRANSACTIONS | address_list | Road, Bengaluru - 560001, Karnataka. ⏎ Borivali- Office No. 203, 2nd Floor, Solita |
| 185 | `ppchf_kim` | TRANSACTIONS | address_list | Gurugram- Office No. 109, First floor, "Vipul Agora" situated at Sector - 28, Me |
| 186 | `ppchf_kim` | TRANSACTIONS | address_list | Nagpur - First Floor, Plot No. 317 K, C.T.S. No. 1656/1, Beside Axis Bank, R.T.  |
| 187 | `ppchf_kim` | TRANSACTIONS | address_list | Yagnik Road, Near Ramkrishna Ashram, Rajkot – 360001, Gujarat. ⏎ Surat- Office no. |
| 188 | `ppchf_kim` | TRANSACTIONS | address_list | Mumbai- 400021,Maharashtra, India. ⏎ Andheri- Office No. 001 (A), Ground Floor, 34 |
| 189 | `ppchf_kim` | TRANSACTIONS | address_list | Chandigarh- SCO 2475-76, 2nd Floor, Sector 22-C, Chandigarh – 160022. ⏎ Chennai- R |
| 190 | `ppchf_kim` | TRANSACTIONS | address_list | Hyderabad- Premises No. 6-3-1085, 6-3-1085/1, 6-3-1086 & 6-3-1085/P, Third Floor |
| 191 | `ppchf_kim` | TRANSACTIONS | address_list | Colony, Nashik – 422002, Maharashtra. ⏎ Noida- Shop No. 19, Block-K, Ground Floor, |
| 192 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Andhra Pradesh: 40 - 1 - 68, Rao & Ratnam Complex, Near Chennupati Petrol Pump,  |
| 193 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Door No. 19 - 10 - 8, (Opp to Passport Office), AIR Bypass Road, Tirupati, Andhr |
| 194 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | No 10-5-65, 1st Floor, Dhanwanthri Complex, Kalinga Road, Opp Chandramouli Depar |
| 195 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 846001. Chattisgarh: First Floor, Plot No. 3, Block No. 1, Priyadarshini Parisar |
| 196 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Complex Near ICICI Bank, Vasco, Goa – 403802 Gujarat: 303 – 304 ,3rd Floor Merca |
| 197 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Everest Building, Harihar Chowk, Opp Shastri Maidan, Limda Chowk, Rajkot, Gujara |
| 198 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Subhadra Complex Urban Bank Road, Mehsana, Gujarat, 384002. 208, Second Floor, ⏎ H |
| 199 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Nr. BK Mercantile Bank, Opp. Old Gunj, Palanpur - 385001. Shop No. 12, M. D. Res |
| 200 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Haryana – 132103. SCO 06, Ground Floor, MR Complex, Near Sonipat Stand Delhi Roa |
| 201 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Store, Near Sanki Rest house, The Mall, Solan, Himachal Pradesh - 173 212. Jammu |
| 202 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Ashoke, Caster Town, Deoghar, Jharkhand – 814112. Municipal Market, Annanda Chow |
| 203 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Kundagol Complex, Opp. Court, Club Road, Hubli, Karnataka- 580029. No. 1, First  |
| 204 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Corporation Bank, Manipal, Karnataka – 576104. Kerala: Building Name Modayil, Do |
| 205 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | KSACS Road, Opp. ESIC Office, Behind Malayala Manorama Muttambalam - P O, Kottay |
| 206 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Shopping Centre, Talap, Kannur, Kerala – 670004. Door No. 18 / 507 (3), Anugraha |
| 207 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Bhopal, Madhya Pradesh – 462011. G - 6, Global Apartment, Kailash Vihar Colony,  |
| 208 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | S Bhagwanganj Sagar, Madhya Pradesh – 470002. Adjacent to our existing Office at |
| 209 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | D - 22, Motiwala Trade Centre, Nirala Bazar, New Samarth Nagar, Opp. HDFC Bank, ⏎  |
| 210 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Siddheshwar Peth, Near Pangal High School, Solapur, Maharashtra – 413001. 117 /  |
| 211 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Shop No. 6, Ground Floor, Anand Plaza Complex, Bharat Nagar, Shivaji Putla Road, |
| 212 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Floor, Near Changedia Medical, Old Vasant Talkies, Dharti Chowk, Maliwada, Ahily |
| 213 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Barakhamba Road, New Delhi 110001. Office Number 112, 1st Floor Mahatta Tower, B |
| 214 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 2nd Floor, J B S Market Complex, Udit Nagar, Rourkela – 769012. C/o. Raj Tibrewa |
| 215 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 141002. 3rd Floor, Bearing Unit No. 313, Mukut House, Amritsar – 143001. 144, Vi |
| 216 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Rajasthan – 305001. 256A, Scheme No. 1, Arya Nagar, Alwar, Rajasthan – 301001. C |
| 217 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Road, Jodhpur, Rajasthan – 342003. B-33, Kalyan Bhawan, Near Triangle Park, Vall |
| 218 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Chittorgarh, Rajasthan – 312001. Tamilnadu: New No. 10 (Old No. 178) M.G.R. Sala |
| 219 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Towers, No. 272/273, Goodshed Street, Madurai – 625001. 197, Seshaiyer Complex, ⏎  |
| 220 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Thillainagar, Trichy, Tamilnadu – 620018. Door No. 86, BA Complex, 1st Floor Sho |
| 221 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Above Time Kids School, Oppsite To Kuttys Frozen Foods, Hosur – 635110. 156A / 1 |
| 222 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | 003. H. No. 2 - 4 - 641, F - 7, First Floor, A. B. K Mall, Old Bus Depot Road, R |
| 223 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Roorkee - 247 667. Uttar Pradesh: First Floor 106 - 108 City Centre, Phase II, 6 |
| 224 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Road, Gorakhpur -273001. 108, First Floor, Shivam Plaza, Opp. Eves Cinema, Hapur |
| 225 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Aligarh, Uttarpradesh – 202001. F - 62 - 63, Second Floor, Butler Plaza, Commerc |
| 226 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Nainital Road, Haldwani, Uttarakhand – 263139. 248, Fort Road Near Amber Hotel,  |
| 227 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Nazrul Sarani, City Centre, Durgapur – 713216. 2/1, Russell Street, 2nd Floor, K |
| 228 | `ppchf_kim` | OFFICIAL POINTS OF ACCEPTANCE | address_list | Local, Dist West Midnapore – 721305. Mouza - Basudevpur, J. L. No. 126, Haldia M |
| 229 | `ppchf_kim` | Expiry Date | boilerplate | Mutual Fund Scheme Name(s) of holder(s) \| Signature(s) of holder**** ⏎ Sole / Firs |
| 230 | `ppchf_kim` | Expiry Date | boilerplate | Sole / First Holder (Mr./Ms.) ⏎ Second Holder (Mr./Ms.) ⏎ Third Holder (Mr./Ms.) |
| 231 | `ppchf_kim` | DECLARATION | declaration | I/We am/are not prohibited from accessing capital markets under any order/ruling |
| 232 | `ppchf_kim` | DECLARATION | declaration | PPFAS Mutual Fund and the application is being made within the limits for the sa |
| 233 | `ppchf_kim` | DECLARATION | declaration | 5. I/We have read, understood and hereby agree to comply with the terms and cond |
| 234 | `ppchf_kim` | DECLARATION | declaration | 10. I/We will indemnify the Fund, AMC, Trustee, RTA and other intermediaries in  |
| 235 | `ppchf_kim` | DECLARATION | declaration | 14. I/We acknowledge that in case any of the above specified information is foun |
| 236 | `ppchf_kim` | DECLARATION | declaration | Intermediaries registered with SEBI /RBI/ IRDA / PFRDA to facilitate single subm |
| 237 | `ppchf_kim` | DECLARATION | declaration | 15. Consent for Telemarketing: I/We hereby accord my/our consent to PPFAS AMC fo |
| 238 | `ppchf_kim` | DECLARATION | declaration | Please ( ) Yes No If Yes, ( ) Repatriation basis Non-repatriation basis ⏎ 18. I/We |
| 239 | `ppchf_kim` | Dated Amount (RS) | boilerplate | ISC Stamp & Signature Nariman Point, Mumbai - 400 021. hase of Units as mentione |
| 240 | `ppchf_kim` | A. General Instructions | fragment | . Submission of such documents by investors shall be full and final investor's |
| 241 | `ppchf_kim` | W. Plans/Options Offered | boilerplate | This page is intentionally left blank |
| 242 | `ppfas_factsheet` | Product Labelling: • To generate | little_text | and Equity ⏎ • Scheme securities. |
| 243 | `ppfas_factsheet` | Compounded Scheme Scheme Benchmark | little_text | Annualised Returns Returns % - Returns % - Returns % - |
| 244 | `ppfas_factsheet` | — | fragment | across portfolio primarily of Equity instruments and debt |
| 245 | `ppfas_factsheet` | Sub Total | little_text | @Arbitrage and Special Situations |
| 246 | `ppfas_factsheet` | Parag Parikh Flexi Cap Fund | fragment | dynamic Equity scheme investing across large cap, mid cap, small cap Stocks. |
| 247 | `ppfas_factsheet` | GCMF | little_text | deifisreviD ⏎ & slacituecamrahP ygolonhcetoiB |
| 248 | `ppfas_factsheet` | An India-centric Scheme | fragment | suitable for long-term capital appreciation |
| 249 | `ppfas_factsheet` | Standard Deviation measures the | fragment | and sold over a particular period. ⏎ relative to a benchmark, adjusted |
| 250 | `ppfas_factsheet` | Source: Internal sources | fragment | is not an indicator or guarantee of future |
| 251 | `ppfas_factsheet` | This Scheme | fragment | and money market instruments. ⏎ under the scheme. |
| 252 | `ppfas_factsheet` | Source: Scheme Performance - Internal Be | little_text | - Quantitative Indicator figures are annualised. |
| 253 | `ppfas_factsheet` | Parikh Conservative Hybrid Fund | fragment | hybrid scheme investing predominantly in debt instruments |
| 254 | `ppfas_factsheet` | Sharpe Ratio | fragment | excess return to determine reward per |
| 255 | `ppfas_factsheet` | Tracking | little_text | Tracking differences, i.e. the annualized |
| 256 | `ppfas_factsheet` | Investment Plan | fragment | calculated at investments based maturity of the |
| 257 | `amfi_investor_corner` | Schedule of Investor Awareness Program | little_text | Knowledge CentreOnline CentreInvestor Centre |
| 258 | `amfi_expense_ratio` | — | boilerplate | Home/ ⏎ Investor Corner/ ⏎ Expense Ratio |
| 259 | `amfi_categorization` | — | boilerplate | Home/ ⏎ Investor Corner/ ⏎ Categorization of Mutual Fund Schemes |
| 260 | `amfi_download_cas` | — | boilerplate | Home/ ⏎ Investor Corner/ ⏎ Download CAS |
| 261 | `amfi_what_is_cas` | — | boilerplate | Home/ ⏎ Investor Corner/ ⏎ Consolidated Account Statement (CAS) |
| 262 | `sebi_investor_charter` | Association of Mutual Funds in India (AM | boilerplate | Yours faithfully, ⏎ Vikash Narnoli ⏎ Deputy General Manager ⏎ Investment Management De |
| 263 | `sebi_investor_charter` | Total Number of Folios: | little_text | III A \| Wrong switch between Schemes |

## 2. Similarity-weighted intent vote

**Where:** `app/query/intent_classifier.py` `_vote`, with the method in settings: `INTENT_VOTE = "inverse_distance"` (default) or `"majority"`, and `INTENT_VOTE_MIN_DISTANCE = 0.01`. Each top-5 neighbour adds 1 / max(1 − similarity, 0.01) to its intent, and the highest total wins.

**Why inverse distance:** I compared vote rules on the practice set before choosing:

| Vote | Practice | Flexi Cap NAV → |
|---|---|---|
| majority (old) | 37/45 | performance ✗ |
| linear sum of similarity | 37/45 | performance ✗ (0.942 vs 0.770 + 0.705) |
| similarity² | 37/45 | performance ✗ |
| similarity⁴ | 35/45 (2 new misses) | n/a |
| **inverse distance** | **37/45** | **factual ✓** (17.2 vs performance 7.7, advice 7.0) |

Only inverse distance lets one very close neighbour beat several distant ones without hurting the practice set.

**Practice set (only; the holdout was not run):**
- Before (majority): **37/45 = 82.2%**
- After (inverse distance): **37/45 = 82.2%**
- **Questions whose result changed: none.** Running `run_intent_eval practice --all` under both settings gives identical predictions for all 45.

**Extra check (leave-one-out over the 159-question bank, not an eval set):** majority 90/159, inverse distance 93/159. Four questions changed:
- "Flexi Cap mein exit load kitna lagta hai?": advice → **factual** ✓
- "Which life insurance policy should I take?": advice → **out_of_scope** ✓
- "Which health insurance plan is good for my family?": advice → **out_of_scope** ✓
- "Flexi Cap ka NAV kitna badha hai?" (expected performance): advice → factual. It was wrong before and is still wrong.

**Tests:** `tests/test_guardrails.py`. The majority-vote unit test was rewritten around the NAV shape (1 close factual vs 4 distant advice), with these tests:
- the weighted vote picks factual
- majority picks advice
- the weight cap (four near-duplicates beat one exact match)
- the majority tie-break (kept)
- an unknown method raises an error

```
124 passed in 2.51s
```
The required and regression intent cases (unit-test `INTENT_CASES` plus the 7 earlier regression questions) are all correct.

### Guardrails output
```
$ python -m app.query.guardrails "What is the NAV of the Flexi Cap fund?"
pii=[] intent=factual method=classifier rule=None general=False
  0.942  factual       What is the latest NAV of the Flexi Cap fund?
  0.770  performance   What returns has the Flexi Cap fund delivered over the last 5 years?
  0.718  advice        Would you choose the Large Cap fund over the Flexi Cap fund?
  0.711  advice        Which is better for me, the Flexi Cap fund or the ELSS fund?
  0.705  performance   Does the Flexi Cap fund give consistent returns?
```
It was `performance` before the change, which would have refused the question. "What is the NAV of Parag Parikh Large Cap Fund?" is also factual, and "How has the Flexi Cap NAV changed this year?" is still performance.

## 3. Retriever output (after both changes)

```
Q: When was the ELSS fund launched?
found=True  scheme=Parag Parikh ELSS Tax Saver Fund  fallback=ppelss_scheme  (threshold 0.35)
  1. 0.577  ppelss_faq             [Parag Parikh ELSS Tax Saver Fund | FAQ | What is an Equity Linked Savings Scheme (ELSS)?]
  2. 0.549  ppelss_kim             [Parag Parikh ELSS Tax Saver Fund | KIM]
  3. 0.547  ppelss_kim             [Parag Parikh ELSS Tax Saver Fund | KIM]
  4. 0.529  ppelss_faq             [Parag Parikh ELSS Tax Saver Fund | FAQ | Are ELSS' subject to any lock-in period?]
  5. 0.528  ppfas_factsheet        [Parag Parikh ELSS Tax Saver Fund | Factsheet | NAV (Net Asset Value)]

Q: Who manages the Flexi Cap fund?
found=True  scheme=Parag Parikh Flexi Cap Fund  fallback=ppfcf_scheme  (threshold 0.35)
  1. 0.674  ppfcf_scheme           [Parag Parikh Flexi Cap Fund | Scheme page | What does the fund invest in?]
  2. 0.672  ppfcf_kim              [Parag Parikh Flexi Cap Fund | KIM | DECLARATION]
  3. 0.669  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Outlook]
  4. 0.669  ppfcf_kim              [Parag Parikh Flexi Cap Fund | KIM]
  5. 0.662  ppfcf_kim              [Parag Parikh Flexi Cap Fund | KIM]

Q: What is the NAV of Parag Parikh Large Cap Fund?
found=True  scheme=Parag Parikh Large Cap Fund  fallback=pplcf_scheme  (threshold 0.35)
  1. 0.836  ppfas_factsheet        [Parag Parikh Large Cap Fund | Factsheet | Direct Plan:]
  2. 0.830  pplcf_scheme           [Parag Parikh Large Cap Fund | Scheme page | Parag Parikh Large Cap Fund]
  3. 0.826  ppfas_factsheet        [Parag Parikh Large Cap Fund | Factsheet | NAV (Net Asset Value)]
  4. 0.824  pplcf_scheme           [Parag Parikh Large Cap Fund | Scheme page | Parag Parikh Large Cap Fund]
  5. 0.821  pplcf_scheme           [Parag Parikh Large Cap Fund | Scheme page | Parag Parikh Large Cap Fund]

Q: What is the NAV of the Flexi Cap fund?
found=True  scheme=Parag Parikh Flexi Cap Fund  fallback=ppfcf_scheme  (threshold 0.35)
  1. 0.758  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | NAV (Net Asset Value)]
  2. 0.698  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Large Cap Mid Cap]
  3. 0.685  ppfcf_kim              [Parag Parikh Flexi Cap Fund | KIM]
  4. 0.683  ppfcf_scheme           [Parag Parikh Flexi Cap Fund | Scheme page | Parag Parikh Flexi Cap Fund]
  5. 0.679  ppfcf_scheme           [Parag Parikh Flexi Cap Fund | Scheme page | What does the fund invest in?]

Q: What is the benchmark of the Conservative Hybrid Fund?
found=True  scheme=Parag Parikh Conservative Hybrid Fund  fallback=ppchf_scheme  (threshold 0.35)
  1. 0.736  ppfas_factsheet        [Parag Parikh Conservative Hybrid Fund | Factsheet | RISKOMETER]
  2. 0.722  ppfas_factsheet        [Parag Parikh Conservative Hybrid Fund | Factsheet | Benchmark]
  3. 0.720  ppfas_factsheet        [Parag Parikh Conservative Hybrid Fund | Factsheet | Change in Previous Month Current Month]
  4. 0.698  ppchf_faq              [Parag Parikh Conservative Hybrid Fund | FAQ]
  5. 0.691  ppfas_factsheet        [Parag Parikh Conservative Hybrid Fund | Factsheet | AMFI Tier I Benchmark Riskometer]

Q: What is the AUM of Flexi Cap?
found=True  scheme=Parag Parikh Flexi Cap Fund  fallback=ppfcf_scheme  (threshold 0.35)
  1. 0.609  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | We have our Skin in the Game]
  2. 0.603  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | AUM (Assets Under Management)]
  3. 0.581  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Large Cap Mid Cap]
  4. 0.571  ppfcf_kim              [Parag Parikh Flexi Cap Fund | KIM | A. General Instructions]
  5. 0.553  ppfcf_scheme           [Parag Parikh Flexi Cap Fund | Scheme page | Parag Parikh Flexi Cap Fund]

Q: What is the expense ratio of Parag Parikh Flexi Cap Fund?
found=True  scheme=Parag Parikh Flexi Cap Fund  fallback=ppfcf_scheme  (threshold 0.35)
  1. 0.922  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Changes in Expense Ratio]
  2. 0.914  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Expense Ratio]
  3. 0.907  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Change in Previous Month Current]
  4. 0.874  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Parag Parikh Flexi Cap Fund]
  5. 0.865  ppfas_factsheet        [Parag Parikh Flexi Cap Fund | Factsheet | Source: Scheme Performance - Internal Benchmark Performance]

Q: What is the lock-in period for Parag Parikh ELSS Tax Saver Fund?
found=True  scheme=Parag Parikh ELSS Tax Saver Fund  fallback=ppelss_scheme  (threshold 0.35)
  1. 0.821  ppelss_faq             [Parag Parikh ELSS Tax Saver Fund | FAQ | Are ELSS' subject to any lock-in period?]
  2. 0.768  ppelss_scheme          [Parag Parikh ELSS Tax Saver Fund | Scheme page | Tax benefits]
  3. 0.757  ppelss_kim             [Parag Parikh ELSS Tax Saver Fund | KIM]
  4. 0.756  ppelss_kim             [Parag Parikh ELSS Tax Saver Fund | KIM]
  5. 0.756  ppelss_kim             [Parag Parikh ELSS Tax Saver Fund | KIM]

Q: How do I download the capital gains statement for ELSS?
found=True  scheme=Parag Parikh ELSS Tax Saver Fund  fallback=ppelss_scheme  (threshold 0.35)
  1. 0.535  ppfas_investor_desk    [PPFAS | Investor Desk (statements) | Request Statements]
  2. 0.529  amfi_download_cas      [AMFI | Download CAS | Download CAS]
  3. 0.518  ppelss_scheme          [Parag Parikh ELSS Tax Saver Fund | Scheme page | Parag Parikh ELSS Tax Saver Fund]
  4. 0.517  ppfas_factsheet        [Parag Parikh ELSS Tax Saver Fund | Factsheet | NAV (Net Asset Value)]
  5. 0.511  ppfas_factsheet        [Parag Parikh ELSS Tax Saver Fund | Factsheet | Description]

```

| Query | Answer chunk | Before this change | After |
|---|---|---|---|
| When was the ELSS fund launched? | `Date of Inception / Allotment` | #8 (0.513) | ❌ #8 (0.513) |
| Who manages the Flexi Cap fund? | `Fund Managers` | outside top 60 | ❌ #68 (0.604) |
| NAV of Large Cap | `NAV (Net Asset Value)` | #3 | ✅ #3 |
| NAV of Flexi Cap | `NAV (Net Asset Value)` | #1 | ✅ #1 |
| Conservative Hybrid benchmark | `Benchmark` | #3 | ✅ **#2** (the junk #1, "- Quantitative Indicator figures are annualised.", was dropped) |
| AUM of Flexi Cap | `AUM (Assets Under Management)` | #2 | ✅ #2 |
| Flexi Cap expense ratio | factsheet Expense Ratio | #1–5 | ✅ unchanged |
| ELSS lock-in | `ppelss_faq` | #1 (0.821) | ✅ unchanged |
| Capital gains statement for ELSS | `ppfas_investor_desk` | #1 (0.535) | ✅ unchanged |

## Remaining misses

The filter removed the address list, cover page and fragment that previously ranked #1–3 for these two questions. What beats the answer chunks now is **real content**:

- **"Who manages the Flexi Cap fund?"** (Fund Managers at 0.604): 67 genuine Flexi Cap chunks score 0.60–0.67. Examples: the FAQ "What does the fund invest in?" (0.674), a KIM consent clause (0.672, only one "I/We", so not caught by the declaration rule), the factsheet outlook, unitholder information and the expense table. They score this high almost entirely from the shared `[Parag Parikh Flexi Cap Fund | …]` header. "manages" barely overlaps with a list of names and titles.
- **"When was the ELSS fund launched?"** (Date of Inception at 0.513): it loses to the ELSS definition FAQ (0.577) and ELSS asset-allocation KIM rows (0.549, 0.547). "launched" doesn't match "Date of Inception / Allotment" for MiniLM.

These are limits of a small embedding model's word matching, not noise, so more filtering won't fix them. Options for a later decision (none done):
1. Add a lexical (BM25) score blended with the vector score. This is the standard fix for keyword questions like these, but it is a retriever and architecture change.
2. Lower the header's weight, e.g. embed the body without the scheme name and rely on the scheme filter, which already restricts results to the scheme. This is a chunking and embedding change that needs a full re-evaluation.
3. Accept for now: the Phase 10 eval measures the real answer rate, and the LLM sees the top 5.

## Files changed

| File | Change |
|---|---|
| `app/ingestion/chunker.py` | `low_content_reason`, filter in `chunk_document`, `write_dropped`, log line |
| `app/query/intent_classifier.py` | `_vote(neighbours, method)` with `inverse_distance` / `majority`; `classify(..., vote=)` |
| `config/settings.py` | `LOW_CONTENT_*`, `DROPPED_CHUNKS_PATH`, `INTENT_VOTE`, `INTENT_VOTE_MIN_DISTANCE` |
| `tests/test_guardrails.py` | vote tests (121 → 124) |
| `Docs/architecture.md` | §5.4 *Low-content filter* (rules table, output file); §6.3 weighted vote; §8 settings rows |
| `data/chunks.jsonl`, `chroma_db/`, **new** `data/dropped_chunks.jsonl` | regenerated by `python -m app.ingest` |

`config/intent_examples.yaml` and `data/processed/` were not changed by this task. They still carry the previous task's uncommitted changes.

## Errors (in full)

None. The usual tokenizer warning appeared during ingestion ("Token indices sequence length is longer than the specified maximum sequence length for this model (642 > 512)"). It comes from token counting before the 256-token split, and all chunks are within the limit.

## What you need to do manually

- **Review the 263 dropped chunks above** (or `data/dropped_chunks.jsonl`). To keep any of them, loosen the matching threshold or pattern in `config/settings.py` and re-run `python -m app.ingest`.
- Decide whether to commit `data/dropped_chunks.jsonl`. It isn't git-ignored and is regenerated on every ingest; committing it keeps the drop list reviewable alongside `chroma_db/`.
- Commit `chroma_db/` and `data/chunks.jsonl` together with the code.
- Decide on the two remaining misses (options above).
