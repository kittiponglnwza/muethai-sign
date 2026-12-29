"""
Stages C, D, E — Build Structured National TSL Dataset Registry & Clean Sample Manifest.

Outputs:
  - `ml/registry/dataset_registry.json` (all 16 verified TSL sources with legal & demographic audit)
  - `ml/registry/datasets/<dataset_id>.json` (per-dataset structured metadata cards)
  - `ml/registry/sample_manifest_clean_v2.jsonl` (per-sample provenance manifest for all 1,579 clean TSL-51 clips + 946 MIT AruchaK clips)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
REG_DIR = ROOT / "registry"
DS_DIR = REG_DIR / "datasets"
REG_DIR.mkdir(parents=True, exist_ok=True)
DS_DIR.mkdir(parents=True, exist_ok=True)

DATASETS: list[dict[str, Any]] = [
    {
        "dataset_id": "tsl51_primary_and_user",
        "name": "TSL-51 (Primary Expert + User Sign & Sentence Subsets)",
        "url": "https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51",
        "organization": "Chulalongkorn University (M.S. Thesis, Namonpas Viriyaroj)",
        "category_targets": ["B_2D_Landmarks", "C_3D_Est_Landmarks", "D_Continuous_Sentences", "F_TSL_Vocabulary", "G_Face_NMM_6pt"],
        "samples": {"isolated_unique_original": 1580, "isolated_valid_qa": 1579, "continuous_sentences": 252, "pre_augmented_rows_excluded": 32014},
        "classes_or_glosses": 52,
        "signers": 3,
        "signer_ids": ["expert_01", "expert_02", "primary_collection_01"],
        "geographic_coverage": "Bangkok / Central Thailand (Chulalongkorn Univ. studio + researcher webcam; exact provinces of expert signers not published)",
        "demographics": "Not published (age/gender undisclosed); all 3 signers observed right-hand dominant (0% LH-only in experts, 1% in user_sign)",
        "data_format": "MediaPipe Holistic 176-column CSV landmarks (21 LH + 21 RH + 6 upper-body pose + 6 face NMM, X/Y/Z) + MP4 videos for user_sign/user_sentence only",
        "annotations": ["sign_id", "thai_gloss", "is_augmented", "signer_name/source", "subset", "continuous_sentence_gloss_and_thai_translation"],
        "license": "CC BY-NC-SA 4.0",
        "commercial_use": False,
        "redistribution": "Permitted under CC BY-NC-SA 4.0 (Non-Commercial, ShareAlike, Attribution)",
        "model_training_allowed": "Yes — Non-Commercial research & educational models only",
        "access_requires_permission": False,
        "download_size": "~1.8 GB (including pre-augmented zips; clean dual tensors ~18.8 MB)",
        "audit_classification": "CONDITIONAL",
        "license_track": "Track_B_NonCommercial",
        "acquisition_status": "ACQUIRED_LOCALLY (ml/data/raw_tsl51/)",
        "known_limitations": [
            "Only 3 unique verified signers (expert_01 missing 5 of 52 classes)",
            "Raw expert RGB videos not published on Hugging Face (CSV landmarks only)",
            "Non-commercial CC BY-NC-SA 4.0 prohibits commercial deployment",
            "Zero left-hand dominant training signers",
            "1 corrupt 1-frame clip in expert_02 and 91 orphan CSVs in user_sign"
        ]
    },
    {
        "dataset_id": "aruchak_mediapipe_thaihandsign",
        "name": "AruchaK Mediapipe_ThaiHandSign",
        "url": "https://github.com/AruchaK/Mediapipe_ThaiHandSign",
        "organization": "Independent / University Student Project (GitHub: AruchaK)",
        "category_targets": ["B_2D_Landmarks", "C_3D_Est_Landmarks", "E_Fingerspelling_Alphabet", "F_TSL_Vocabulary"],
        "samples": {"clips_verified_local": 946},
        "classes_or_glosses": 90,
        "signers": "Unknown (no signer_id metadata; internal duplicate analysis indicates 1-3 student signers)",
        "geographic_coverage": "Unknown (Thailand, region undisclosed)",
        "demographics": "Not published",
        "data_format": "MediaPipe Holistic 1662-dim NumPy arrays (.npz/.npy, 15 frames/clip)",
        "annotations": ["class_folder_label (41 Thai consonants + 49 words/careers/political names)"],
        "license": "MIT",
        "commercial_use": True,
        "redistribution": "Permitted under MIT License with copyright notice",
        "model_training_allowed": "Yes (commercial and non-commercial)",
        "access_requires_permission": False,
        "download_size": "40.9 MB repo + ~80 MB local .npz",
        "audit_classification": "APPROVED",
        "license_track": "Track_A_CommercialSafe",
        "acquisition_status": "ACQUIRED_LOCALLY (ml/data/raw_aruchak/)",
        "known_limitations": [
            "Zero signer_id metadata — cannot be used for signer-independent test splits",
            "High internal repetition: 10,635 clip pairs >= 0.992 cosine similarity (950 pairs >= 0.998) across 940 non-empty clips",
            "Short 15-frame clips; unverified native-Deaf linguistic validation",
            "3 vocabulary overlaps with TSL-51 (hello/สวัสดี, today/วันนี้, อะไร)"
        ]
    },
    {
        "dataset_id": "tsl_one_s",
        "name": "TSL-ONE-S: Real-World Thai Sign Language Dataset (IEEE Access 2026)",
        "url": "https://tsl-one.github.io",
        "code_url": "https://github.com/JChaloton/tsl-one-s-v2",
        "paper_doi": "10.1109/ACCESS.2026.3670970",
        "organization": "Jirapong Chalotonpised, Wen-Hui Chen, Wuttichai Vijitkunsawat, Yu-Chen Lin (IEEE Access Vol. 14, 2026)",
        "category_targets": ["A_Raw_RGB_Videos", "B_2D_Landmarks", "C_3D_Est_Landmarks", "F_TSL_Vocabulary", "J_Permission_Required"],
        "samples": {"videos": 4152},
        "classes_or_glosses": 184,
        "signers": 29,
        "geographic_coverage": "4 regions of Thailand across 9 schools for the deaf (highest geographic diversity found nationwide)",
        "demographics": "Diverse age groups and genders reported in IEEE Access 2026; exact per-signer breakdown behind access gate",
        "data_format": "Original RGB MP4 videos + MediaPipe .npy pose/hand landmarks",
        "annotations": ["184 word-level glosses across 8 thematic categories", "official signer-independent split protocol"],
        "license": "Non-Commercial Research Upon Request (code repo tsl-one-s-v2 is MIT; video/landmark dataset requires approval)",
        "commercial_use": False,
        "redistribution": "Prohibited without author permission",
        "model_training_allowed": "Yes for non-commercial research ONLY after request approval",
        "access_requires_permission": True,
        "download_size": "Not publicly listed (gated)",
        "audit_classification": "PERMISSION_REQUIRED",
        "license_track": "Track_B_NonCommercial",
        "acquisition_status": "PENDING_HUMAN_REQUEST (submit official form at https://tsl-one.github.io)",
        "known_limitations": [
            "Gated behind Formspree approval (never bypassed)",
            "Non-commercial research only",
            "Word-level isolated signs (no continuous sentence glosses)"
        ]
    },
    {
        "dataset_id": "signverse_2m_tsq",
        "name": "SignVerse-2M (Thai Sign Language `tsq` Subset)",
        "url": "https://huggingface.co/datasets/SignerX/SignVerse-2M",
        "paper_url": "https://arxiv.org/abs/2605.01720",
        "organization": "SignerX Research Collective (May 2026)",
        "category_targets": ["B_2D_Landmarks", "D_Continuous_Sentences", "G_Face_NMM_DWPose"],
        "samples": {"thai_tsq_videos_verified_from_metadata": 106, "split_breakdown": {"train": 96, "val": 5, "test": 5}, "total_multilingual_videos": 39197},
        "classes_or_glosses": "Open-vocabulary subtitle-aligned continuous signing",
        "signers": "Unknown (derived from public YouTube videos; signer IDs not annotated)",
        "geographic_coverage": "Unknown (online Thai sign channels)",
        "demographics": "Not published",
        "data_format": "DWPose whole-body keypoints (body + hands + face) + subtitle metadata (NO raw RGB videos redistributed)",
        "annotations": ["weak subtitle-level text alignment (no isolated gloss boundaries)"],
        "license": "CC BY-NC 4.0 (applies to derived DWPose keypoints & metadata; source videos remain under creator rights)",
        "commercial_use": False,
        "redistribution": "Derived keypoints under CC BY-NC 4.0; raw videos not redistributed",
        "model_training_allowed": "Non-commercial research only",
        "access_requires_permission": False,
        "download_size": "Multi-GB full multilingual archive (micro_dataset.zip = 70.8 MB)",
        "audit_classification": "CONDITIONAL",
        "license_track": "Track_B_NonCommercial",
        "acquisition_status": "CATALOGUED_FOR_FUTURE_CSLR (106 tsq videos; requires DWPose->MediaPipe mapping)",
        "known_limitations": [
            "Only 106 Thai (`tsq`) videos out of 39,197 total multilingual videos",
            "DWPose skeleton topology differs from browser MediaPipe Tasks topology",
            "Weak subtitle alignment (no word-level gloss timestamps)",
            "Non-commercial CC BY-NC 4.0"
        ]
    },
    {
        "dataset_id": "nectec_ait_tsl_multitier",
        "name": "NECTEC / AIT / Mahidol / ThaiPBS Thai Sign Language Multi-tier Corpus",
        "url": "https://ait.ac.th/project/development-of-sign-language-intelligence-and-its-applications/",
        "secondary_urls": ["https://www.nectec.or.th", "https://aiforthai.in.th"],
        "organization": "NECTEC (NSTDA), Asian Institute of Technology (AIT), Mahidol University (Ratchasuda College), ThaiPBS, NII Japan",
        "category_targets": ["A_Raw_RGB_Videos", "D_Continuous_Sentences", "G_Face_NMM", "I_Linguistic_ELAN_Gloss", "J_Permission_Required"],
        "samples": "Not publicly disclosed",
        "classes_or_glosses": "Continuous broadcast & multi-tier linguistically annotated TSL",
        "signers": "Not publicly disclosed (includes professional ThaiPBS interpreters & Deaf consultants)",
        "geographic_coverage": "National broadcast standard (Central / Bangkok standard TSL)",
        "demographics": "Not publicly disclosed",
        "data_format": "Video + ELAN (.eaf) multi-tier linguistic annotations (glosses, NMM, translations)",
        "annotations": ["ELAN multi-tier glosses", "non-manual markers", "Thai sentence translations"],
        "license": "Institutional / Restricted (no public open-source archive on AI for Thai or GitHub as of Dec 2026)",
        "commercial_use": False,
        "redistribution": "Prohibited without institutional MoU",
        "model_training_allowed": "Only under formal MoU / institutional research agreement",
        "access_requires_permission": True,
        "download_size": "Not publicly available",
        "audit_classification": "PERMISSION_REQUIRED",
        "license_track": "Track_B_NonCommercial",
        "acquisition_status": "PENDING_INSTITUTIONAL_MOU (contact NECTEC LST / AIT / Mahidol Ratchasuda)",
        "known_limitations": [
            "No direct public download portal",
            "Requires formal academic/accessibility institutional partnership"
        ]
    },
    {
        "dataset_id": "one_stage_tfs_mendeley",
        "name": "One-Stage-TFS: Thai One-Stage Fingerspelling Dataset",
        "url": "https://data.mendeley.com/datasets/rknd3wbz42/1",
        "paper_url": "https://arxiv.org/abs/2411.02768",
        "organization": "Rajabhat Maha Sarakham University (S. Lata & O. Surinta)",
        "category_targets": ["E_Fingerspelling_Alphabet", "J_Permission_Required"],
        "samples": {"static_images": 7200},
        "classes_or_glosses": 15,
        "signers": 54,
        "geographic_coverage": "Northeastern Thailand (Maha Sarakham — 14 Special Ed students + 40 general contributors)",
        "demographics": "14 experienced Special Education students + 40 non-signers (age/gender details in Data-in-Brief)",
        "data_format": "Static DSLR JPG images + XML hand bounding boxes",
        "annotations": ["15 static one-stage Thai fingerspelling consonants", "XML hand bboxes"],
        "license": "CC BY-NC-ND 4.0 (reported in paper; Mendeley API 404 requires author confirmation)",
        "commercial_use": False,
        "redistribution": "No Derivatives (ND) clause restricts derivative model/landmark redistribution",
        "model_training_allowed": "Requires written license clarification from authors due to ND clause",
        "access_requires_permission": True,
        "download_size": "Not verified via API (404)",
        "audit_classification": "CONDITIONAL",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "HELD_PENDING_ND_LICENSE_CLARIFICATION",
        "known_limitations": [
            "CC BY-NC-ND 4.0 No-Derivatives clause creates legal risk for distributing derived landmark models",
            "Static 1-frame consonants only (15 of 44 Thai consonants; no dynamic words)",
            "40 of 54 contributors are non-signers; no L/R hand metadata"
        ]
    },
    {
        "dataset_id": "poh_vr_1k_kaggle",
        "name": "poh_vr_1k (Point-on-Hand Thai Finger Spelling Dataset)",
        "url": "https://www.kaggle.com/datasets/s0ngkran/poh-vr-1k",
        "organization": "MIWAI / Thai Computer Vision Researchers (Kaggle: s0ngkran)",
        "category_targets": ["B_2D_Landmarks", "E_Fingerspelling_Alphabet"],
        "samples": {"static_images": 1000, "splits": {"train": 698, "val": 153, "test": 149}},
        "classes_or_glosses": 11,
        "signers": "Unknown (not documented publicly)",
        "geographic_coverage": "Unknown (Thailand)",
        "demographics": "Not published",
        "data_format": "1,000 static 720x720 RGB images + 19 hand keypoints",
        "annotations": ["11 Point-on-Hand TFS classes (0..10)", "19 keypoints"],
        "license": "Kaggle dataset page requires authenticated inspection to verify exact SPDX license",
        "commercial_use": False,
        "redistribution": "Unverified",
        "model_training_allowed": "Requires license verification before download/training",
        "access_requires_permission": True,
        "download_size": "Unverified (Kaggle auth required)",
        "audit_classification": "CONDITIONAL",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "DEFERRED_MODALITY_AND_LICENSE_CHECK (static 11-class PoH fingerspelling only)",
        "known_limitations": [
            "Static single-frame Point-on-Hand subset (11 classes only)",
            "19 keypoints (differs from 21-point MediaPipe schema)",
            "No signer IDs or verified commercial license"
        ]
    },
    {
        "dataset_id": "nadt_thsl_database",
        "name": "NADT Thai Sign Language Database (ฐานข้อมูลภาษามือไทย สมาคมคนหูหนวกแห่งประเทศไทย)",
        "url": "https://www.th-sl.com",
        "secondary_urls": ["https://www.nadt.or.th"],
        "organization": "National Association of the Deaf in Thailand (NADT) & Fund for Empowerment of Persons with Disabilities",
        "category_targets": ["H_Public_Dictionaries", "J_Permission_Required"],
        "samples": {"dictionary_entries": ">9,000 video entries"},
        "classes_or_glosses": ">9,000 Thai vocabulary entries",
        "signers": "Multiple certified Thai Deaf signers (exact count undisclosed)",
        "geographic_coverage": "National standard Thai Sign Language (with selected regional vocabulary notes)",
        "demographics": "Native/fluent Thai Deaf demonstrators",
        "data_format": "Web-hosted educational reference videos",
        "annotations": ["Thai word", "category", "video demonstration"],
        "license": "Copyrighted Institutional Educational Resource (All Rights Reserved — NO ML scraping license)",
        "commercial_use": False,
        "redistribution": "Prohibited",
        "model_training_allowed": "NO without explicit written partnership & license from NADT",
        "access_requires_permission": True,
        "download_size": "Not downloadable (web dictionary only)",
        "audit_classification": "PERMISSION_REQUIRED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "NEVER_SCRAPED — Contact NADT for official partnership",
        "known_limitations": [
            "Single demonstration video per word (insufficient multi-signer variance alone)",
            "Strictly copyrighted — scraping prohibited"
        ]
    },
    {
        "dataset_id": "ttrs_dictionary_and_fingerspelling",
        "name": "TTRS Thai Sign Language & Fingerspelling Video Library (ศูนย์บริการถ่ายทอดการสื่อสารแห่งประเทศไทย)",
        "url": "https://ttrs.or.th",
        "secondary_urls": ["https://apidic.ttrs.or.th"],
        "organization": "Thai Telecommunication Relay Service (TTRS) / Universal Foundation for Persons with Disabilities",
        "category_targets": ["E_Fingerspelling_Alphabet", "H_Public_Dictionaries", "J_Permission_Required"],
        "samples": "Hundreds to thousands of categorized vocabulary & ก-ฮ fingerspelling videos",
        "classes_or_glosses": "Categorized everyday vocabulary + Thai alphabet fingerspelling",
        "signers": "Professional TTRS Deaf/interpreter demonstrators",
        "geographic_coverage": "National Standard TSL (Thailand)",
        "demographics": "Not published",
        "data_format": "Web-hosted reference videos",
        "annotations": ["Thai gloss", "category", "fingerspelling letter"],
        "license": "Copyrighted Educational Service (NO open ML license)",
        "commercial_use": False,
        "redistribution": "Prohibited",
        "model_training_allowed": "NO without written TTRS permission",
        "access_requires_permission": True,
        "download_size": "Not downloadable",
        "audit_classification": "PERMISSION_REQUIRED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "NEVER_SCRAPED — Contact TTRS for official API/research permission",
        "known_limitations": ["Copyrighted reference videos; TSL-51 expert_scraped already flagged copyright warnings"]
    },
    {
        "dataset_id": "royal_society_tsl_dictionary",
        "name": "Royal Society of Thailand TSL Dictionary (พจนานุกรมภาษามือไทย ฉบับราชบัณฑิตยสภา)",
        "url": "https://www.orst.go.th",
        "organization": "Office of the Royal Society of Thailand (สำนักงานราชบัณฑิตยสภา) & Foundation for the Deaf",
        "category_targets": ["H_Public_Dictionaries", "J_Permission_Required"],
        "samples": "Standardized reference books & video entries",
        "classes_or_glosses": "Standardized everyday Thai Sign Language vocabulary",
        "signers": "Official standardized demonstrators",
        "geographic_coverage": "National Standard TSL",
        "demographics": "Not published",
        "data_format": "Reference text/illustrations/web videos",
        "annotations": ["Official Thai gloss definitions & handshape descriptions"],
        "license": "Government / Institutional Copyright (NO open ML scraping license)",
        "commercial_use": False,
        "redistribution": "Prohibited",
        "model_training_allowed": "NO without written Royal Society permission",
        "access_requires_permission": True,
        "download_size": "N/A",
        "audit_classification": "PERMISSION_REQUIRED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "LEXICAL_REFERENCE_ONLY (never scraped)",
        "known_limitations": ["Not an ML multi-signer corpus; valuable as authoritative gloss standardization reference"]
    },
    {
        "dataset_id": "ratchasuda_mahidol_deaf_studies",
        "name": "Ratchasuda Institute (Mahidol University) TSL Linguistic & NMM Discourse Studies",
        "url": "https://rs.mahidol.ac.th",
        "organization": "Ratchasuda Institute, Faculty of Medicine Ramathibodi Hospital, Mahidol University",
        "category_targets": ["G_Face_NMM", "I_Linguistic_ELAN_Gloss", "J_Permission_Required"],
        "samples": "Academic theses & classroom/discourse ELAN annotations (not publicly downloadable)",
        "classes_or_glosses": "Discourse-level TSL grammar & non-manual markers",
        "signers": "Thai Deaf educators & Deaf students (institutional IRB protected)",
        "geographic_coverage": "Nakhon Pathom / Central Thailand + nationwide Deaf student body",
        "demographics": "IRB-protected institutional cohorts",
        "data_format": "ELAN (.eaf) + video (internal research archives)",
        "annotations": ["Manual glosses", "eyebrow/mouthing/head-tilt NMM tiers", "syntactic boundaries"],
        "license": "Institutional Academic / IRB Restricted",
        "commercial_use": False,
        "redistribution": "Prohibited",
        "model_training_allowed": "Only via formal IRB-approved research collaboration with Mahidol University",
        "access_requires_permission": True,
        "download_size": "Not public",
        "audit_classification": "PERMISSION_REQUIRED",
        "license_track": "Track_B_NonCommercial",
        "acquisition_status": "PENDING_ACADEMIC_COLLABORATION",
        "known_limitations": ["Not publicly hosted; critical partner for linguistically validated gloss-to-Thai grammar and NMM tiers"]
    },
    {
        "dataset_id": "ban_khor_and_indigenous_sign_archives",
        "name": "Ban Khor Sign Language (`bfk`) & Historical Bangkok/Chiang Mai Sign Surveys (SIL / LangArchive-TH / ELAR)",
        "url": "https://www.sil.org/resources/archives/42828",
        "secondary_urls": ["https://www.langarchive-th.org"],
        "organization": "Angela M. Nonaka, James C. Woodward, SIL International, Mahidol LangArchive-TH / ELAR",
        "category_targets": ["I_Linguistic_ELAN_Gloss", "J_Permission_Required"],
        "samples": "Linguistic survey wordlists, SignWriting transcriptions, and restricted field archives",
        "classes_or_glosses": "Comparative linguistic wordlists (NOT Modern Standard TSL ML corpus)",
        "signers": "Endangered village & elderly urban signers",
        "geographic_coverage": "Isan (Ban Khor, Nakhon Ratchasima / Nakhon Phanom villages), Chiang Mai (Northern), Old Bangkok",
        "demographics": "Deaf & hearing shared-signing villagers (Ban Khor); elderly historical signers",
        "data_format": "Survey PDFs, SignWriting transcriptions, restricted anthropological archives",
        "annotations": ["Comparative lexicostatistics", "sociolinguistic documentation"],
        "license": "Academic Survey / Restricted Community Field Archive",
        "commercial_use": False,
        "redistribution": "Restricted",
        "model_training_allowed": "NO — and LINGUISTICALLY DISTINCT from Modern Standard TSL (`tsq`)",
        "access_requires_permission": True,
        "download_size": "Survey documents only",
        "audit_classification": "REJECTED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "LINGUISTIC_REFERENCE_ONLY — NEVER MERGE WITH MODERN TSL",
        "known_limitations": [
            "Ban Khor Sign Language (ISO 639-3: bfk) is an independent village language isolate, NOT a dialect of TSL (tsq)",
            "Old Chiang Mai & Old Bangkok Sign Languages are historical/moribund varieties, distinct from Modern Standard TSL"
        ]
    },
    {
        "dataset_id": "tsl51_expert_scraped",
        "name": "TSL-51 Web-Scraped Subset (`expert_scraped.zip`)",
        "url": "https://huggingface.co/datasets/Namonpas/thai-sign-language-tsl51",
        "organization": "Scraped from NADT, Royal Society, TTRS (bundled inside TSL-51 repo)",
        "category_targets": ["B_2D_Landmarks", "C_3D_Est_Landmarks"],
        "samples": {"unique_originals": 122, "augmented_rows": 12078},
        "classes_or_glosses": 47,
        "signers": "Unknown (`signer_name` blank)",
        "geographic_coverage": "Unknown",
        "demographics": "Unknown",
        "data_format": "MediaPipe Holistic 176-col CSVs",
        "annotations": ["sign_id (no signer attribution)"],
        "license": "Third-party copyright warning explicitly noted in TSL-51 README",
        "commercial_use": False,
        "redistribution": "Prohibited",
        "model_training_allowed": "NO (copyright warning + unattributed signers)",
        "access_requires_permission": True,
        "download_size": "631.5 MB zip (present locally but quarantined)",
        "audit_classification": "REJECTED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "QUARANTINED_EXCLUDED",
        "known_limitations": ["Explicit copyright warning in upstream README; unattributed signers"]
    },
    {
        "dataset_id": "wassidak_thai_sign_translator",
        "name": "wassidak/Thai-sign-language-translator",
        "url": "https://github.com/wassidak/Thai-sign-language-translator",
        "organization": "GitHub user `wassidak`",
        "category_targets": ["B_2D_Landmarks", "C_3D_Est_Landmarks", "F_TSL_Vocabulary"],
        "samples": {"sequences_local": 930},
        "classes_or_glosses": 31,
        "signers": "Unknown (no signer_id metadata)",
        "geographic_coverage": "Unknown",
        "demographics": "Not published",
        "data_format": "MediaPipe Holistic 1662-dim .npy",
        "annotations": ["31 Thai phrase/word folder labels"],
        "license": "None (UNLICENSED — All Rights Reserved by default; verified via GitHub API `license: null`)",
        "commercial_use": False,
        "redistribution": "Prohibited without author license",
        "model_training_allowed": "NO — unlicensed repository",
        "access_requires_permission": True,
        "download_size": "431.3 MB",
        "audit_classification": "REJECTED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "QUARANTINED_EXCLUDED (legacy local copy untouched, excluded from clean training)",
        "known_limitations": ["No open-source license", "No signer IDs"]
    },
    {
        "dataset_id": "meprxxw_thai_sign_language",
        "name": "meprxxw/Thai-Sign-Language",
        "url": "https://github.com/meprxxw/Thai-Sign-Language",
        "organization": "GitHub user `meprxxw`",
        "category_targets": ["B_2D_Landmarks"],
        "samples": "Unverified (not downloaded due to missing license)",
        "classes_or_glosses": "Unverified",
        "signers": "Unknown",
        "geographic_coverage": "Unknown",
        "demographics": "Not published",
        "data_format": "MediaPipe .npy / .parquet landmarks",
        "annotations": ["Folder labels"],
        "license": "None (UNLICENSED — All Rights Reserved; verified via GitHub API `license: null`)",
        "commercial_use": False,
        "redistribution": "Prohibited",
        "model_training_allowed": "NO — unlicensed repository",
        "access_requires_permission": True,
        "download_size": "45.3 MB",
        "audit_classification": "REJECTED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "NOT_DOWNLOADED (rejected on license audit)",
        "known_limitations": ["No license file", "No provenance or signer metadata"]
    },
    {
        "dataset_id": "thaisignvis_kaggle",
        "name": "ThaiSignVis (Kaggle — TPchannel Parliamentary TV Broadcasts)",
        "url": "https://www.kaggle.com/datasets/thanawuttimpitak/thaisignvis",
        "organization": "Thanawut Timpitak (Kaggle)",
        "category_targets": ["A_Raw_RGB_Videos", "D_Continuous_Sentences"],
        "samples": {"long_broadcast_videos": 153, "approx_hours": 1000},
        "classes_or_glosses": "Open-vocabulary parliamentary speech (auto-ASR captions)",
        "signers": "Broadcast TV interpreters (unattributed, no consent metadata)",
        "geographic_coverage": "National parliamentary TV (Bangkok)",
        "demographics": "Not published",
        "data_format": "Broadcast video + bounding boxes (`detection_results.csv`) + auto-ASR `transcript.json`",
        "annotations": ["Noisy YouTube auto-generated Thai captions (not gloss-aligned)"],
        "license": "Unverified third-party TV broadcast copyright (TPchannel)",
        "commercial_use": False,
        "redistribution": "Prohibited / unclear broadcast rights",
        "model_training_allowed": "NO — unverified third-party broadcast copyright & missing interpreter consent",
        "access_requires_permission": True,
        "download_size": "Multi-GB (Kaggle auth required)",
        "audit_classification": "REJECTED",
        "license_track": "Track_X_Excluded",
        "acquisition_status": "NOT_DOWNLOADED (rejected on copyright & consent audit)",
        "known_limitations": ["Third-party broadcast copyright", "Noisy unaligned ASR transcripts", "No signer consent"]
    },
    {
        "dataset_id": "muethai_dataset_studio",
        "name": "MueThai Sign First-Party Consented Dataset Studio (In-App)",
        "url": "local://src/studio/datasetStudio.ts",
        "organization": "MueThai Sign Project (First-Party)",
        "category_targets": ["B_2D_Landmarks", "C_3D_Est_Landmarks", "D_Continuous_Sentences", "F_TSL_Vocabulary", "G_Face_NMM_6pt"],
        "samples": {"collected_to_date": 0, "ready_for_collection": True},
        "classes_or_glosses": "52 core TSL + custom regional/everyday glosses",
        "signers": "Designed for 15-50+ consented multi-regional Thai signers with pseudonymous signer_id",
        "geographic_coverage": "Target: All 7 Thai regions (Northern, Northeastern, Central, Southern, Eastern, Western, Bangkok)",
        "demographics": "Optional anonymized handedness, lighting, camera angle, region, proficiency metadata",
        "data_format": "Schema `muethai.dataset.v2` JSONL (MediaPipe Tasks 21 LH + 21 RH + 6 Pose + consented 6 Face NMM)",
        "annotations": ["sign_id", "normalized_gloss", "thai_text", "expert_verification_status", "consent_record"],
        "license": "First-Party Consented Commercial-Safe License",
        "commercial_use": True,
        "redistribution": "Controlled per consent terms",
        "model_training_allowed": "Yes (Track A Commercial-Safe)",
        "access_requires_permission": False,
        "download_size": "On-device local JSONL export",
        "audit_classification": "APPROVED",
        "license_track": "Track_A_CommercialSafe",
        "acquisition_status": "DEPLOYED_IN_APP (ready for nationwide collection campaign)",
        "known_limitations": ["0 clips collected so far — requires structured multi-regional collection with Thai Deaf partners"]
    }
]


def main() -> None:
    # 1. Write master registry and individual per-dataset metadata files
    summary = {
        "registry_version": "muethai.registry.v1",
        "audit_date": "2026-12-29",
        "total_sources_audited": len(DATASETS),
        "classification_counts": {
            cls: sum(1 for d in DATASETS if d["audit_classification"] == cls)
            for cls in ("APPROVED", "CONDITIONAL", "PERMISSION_REQUIRED", "REJECTED")
        },
        "datasets": DATASETS,
    }
    (REG_DIR / "dataset_registry.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for ds in DATASETS:
        (DS_DIR / f"{ds['dataset_id']}.json").write_text(json.dumps(ds, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Build sample-level provenance manifest for all locally acquired clean/approved samples
    label_map = json.loads((REPO_ROOT / "public" / "models" / "label_map_dual_52.json").read_text(encoding="utf-8"))
    d2 = np.load(ROOT / "data" / "dual_v1" / "tsl51_2d_splits.npz", allow_pickle=True)
    records: list[dict[str, Any]] = []

    for signer_id, xk, yk, idk, hk, split_role in [
        ("expert_02", "X_expert_02", "y_expert_02", "ids_expert_02", "hashes_expert_02", "train_p1_p2"),
        ("expert_01", "X_expert_01", "y_expert_01", "ids_expert_01", "hashes_expert_01", "val_p1_train_p2"),
        ("primary_collection_01", "X_test_unseen", "y_test_unseen", "ids_test_unseen", "hashes_test_unseen", "frozen_unseen_test"),
    ]:
        X, y, ids, hashes = d2[xk], d2[yk], d2[idk], d2[hk]
        for i in range(len(y)):
            lm = label_map[int(y[i])]
            lh_r = float(np.mean(X[i, :, 84] > 0.5))
            rh_r = float(np.mean(X[i, :, 85] > 0.5))
            handedness_type = "two_hand" if (lh_r > 0.25 and rh_r > 0.25) else ("right_only" if rh_r > 0.25 else ("left_only" if lh_r > 0.25 else "none"))
            records.append({
                "sample_id": f"tsl51::{signer_id}::{ids[i]}",
                "source_dataset": "tsl51_primary_and_user",
                "license": "CC BY-NC-SA 4.0",
                "license_track": "Track_B_NonCommercial",
                "signer_id": signer_id,
                "geographic_origin": "Bangkok / Central Thailand (Chulalongkorn Univ.)",
                "split_role": split_role,
                "original_label": lm["sign_id"],
                "normalized_gloss": lm["thai"],
                "english_gloss": lm["english"],
                "class_id_52": int(y[i]),
                "handedness_type": handedness_type,
                "face_nmm_available": True,
                "z_provenance": "rgb_estimated_mediapipe_wrist_relative",
                "sha256_2d": str(hashes[i]),
                "preprocessing_history": ["qa_min_frames_8", "isotropic_shoulder_norm", "lap_rest_suppress", "active_trim", "resample_24"],
            })

    # Also register AruchaK MIT clips separately (Track A Commercial-Safe, strictly isolated from Track B test)
    ar_dir = ROOT / "data" / "raw_aruchak"
    if ar_dir.exists():
        for npz_f in sorted(ar_dir.glob("*.npz")):
            arr = np.load(npz_f)["clips"]
            for ci in range(arr.shape[0]):
                h = hashlib.sha256(np.round(arr[ci].astype(np.float32), 4).tobytes()).hexdigest()
                records.append({
                    "sample_id": f"aruchak::{npz_f.stem}::{ci:03d}",
                    "source_dataset": "aruchak_mediapipe_thaihandsign",
                    "license": "MIT",
                    "license_track": "Track_A_CommercialSafe",
                    "signer_id": "unknown_aruchak_unattributed",
                    "geographic_origin": "Unknown (Thailand)",
                    "split_role": "track_a_isolated_oov_or_mit_only",
                    "original_label": npz_f.stem,
                    "normalized_gloss": npz_f.stem,
                    "english_gloss": "",
                    "class_id_52": None,
                    "handedness_type": "unverified_holistic_1662",
                    "face_nmm_available": True,
                    "z_provenance": "rgb_estimated_mediapipe_holistic",
                    "sha256_2d": h,
                    "preprocessing_history": ["raw_1662_holistic_npz"],
                })

    manifest_path = REG_DIR / "sample_manifest_clean_v2.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Registry built: {len(DATASETS)} sources -> {REG_DIR / 'dataset_registry.json'}")
    print(f"Classifications: {summary['classification_counts']}")
    print(f"Sample manifest: {len(records)} provenance-tracked samples -> {manifest_path}")


if __name__ == "__main__":
    main()
