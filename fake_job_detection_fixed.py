# ================================================================
# HYBRID INTELLIGENT FAKE JOB DETECTION SYSTEM
# FIXED VERSION - Windows Compatible (Python 3.14, cp1252 safe)
# Run: press F5 in VS Code OR right-click -> Run Python File
# ================================================================

import subprocess, sys, os

# Force UTF-8 output so Windows terminal does not crash
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

def install(pkg):
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", pkg, "-q"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

REQUIRED = ['pandas', 'numpy', 'scikit-learn', 'matplotlib', 'seaborn', 'scipy']
OPTIONAL  = ['wordcloud', 'xgboost']

print("=" * 60)
print("  CHECKING & INSTALLING PACKAGES")
print("=" * 60)

for pkg in REQUIRED:
    imp = pkg.replace('-', '_').replace('scikit_learn', 'sklearn')
    try:
        __import__(imp)
        print("  OK  " + pkg)
    except ImportError:
        print("  Installing " + pkg + "...", end=' ', flush=True)
        try:
            install(pkg)
            print("Done")
        except Exception as e:
            print("FAILED - " + str(e))
            sys.exit(1)

WORDCLOUD_OK = False
XGBOOST_OK   = False
for pkg in OPTIONAL:
    try:
        __import__(pkg)
        if pkg == 'wordcloud': WORDCLOUD_OK = True
        if pkg == 'xgboost':   XGBOOST_OK   = True
        print("  OK  " + pkg + " (optional)")
    except ImportError:
        try:
            install(pkg)
            if pkg == 'wordcloud': WORDCLOUD_OK = True
            if pkg == 'xgboost':   XGBOOST_OK   = True
            print("  OK  " + pkg + " (optional - just installed)")
        except:
            print("  SKIP " + pkg + " (optional - not available)")

print("=" * 60)
print("  All required packages ready!")
print("=" * 60)

# ================================================================
# IMPORTS
# ================================================================
import pandas as pd
import numpy as np
import re, random, warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')   # no display needed - saves files instead
import matplotlib.pyplot as plt
import seaborn as sns
plt.style.use('seaborn-v0_8-whitegrid')

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model            import LogisticRegression
from sklearn.ensemble                import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm                     import SVC
from sklearn.model_selection         import train_test_split
from sklearn.preprocessing           import StandardScaler
from sklearn.utils                   import resample
from sklearn.metrics                 import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, auc
)

if XGBOOST_OK:
    from xgboost import XGBClassifier
if WORDCLOUD_OK:
    from wordcloud import WordCloud

print("\n[OK] All imports successful")
print("     Python  : " + sys.version.split()[0])
print("     Pandas  : " + pd.__version__)
print("     Sklearn : " + __import__('sklearn').__version__)

# ================================================================
# STEP 2: LOAD OR GENERATE DATASET
# ================================================================
random.seed(42)
np.random.seed(42)

FAKE_TITLES = [
    "URGENT! Work From Home Earn 5000 Daily",
    "Earn 10000 Monthly No Experience Required",
    "Data Entry Part Time Quick Money Online",
    "Online Part Time Opportunity Immediate Joining",
    "No Interview Needed Apply Now Guaranteed Income",
]
REAL_TITLES = [
    "Senior Software Engineer Python Backend",
    "Digital Marketing Manager B2B",
    "Data Scientist Machine Learning",
    "HR Business Partner Operations",
    "Product Manager SaaS Platform",
]
FAKE_DESC = [
    "Earn big money fast from home. No experience needed. Urgent recruitment. Contact on WhatsApp immediately.",
    "Make 10000 daily. No skill required. Contact us on WhatsApp now. Anyone can apply. Guaranteed income.",
    "Guaranteed income. Part time work from home. No interview required. Apply now urgently. Simple tasks.",
    "Urgent job. High salary. Work from home. Simple copy paste work. No experience needed. Instant joining.",
]
REAL_DESC = [
    "We are seeking experienced Python developers to join our engineering team. 5 plus years required.",
    "The candidate should have 3 or more years of experience in digital marketing strategy and analytics.",
    "You will work on ML pipelines, model deployment, and large scale data analysis. PhD preferred.",
    "Responsible for talent acquisition, performance management, and employee engagement programs.",
]

print("\n[STEP 2] Loading dataset...")

try:
    df = pd.read_csv('fake_job_postings.csv')
    print("         Kaggle dataset loaded: " + str(df.shape[0]) + " rows")
except FileNotFoundError:
    print("         fake_job_postings.csv not found.")
    print("         Generating synthetic demo dataset (2000 rows)...")
    rows = []
    for _ in range(2000):
        is_fake = random.random() < 0.25
        if is_fake:
            rows.append({
                'title'             : random.choice(FAKE_TITLES),
                'description'       : random.choice(FAKE_DESC),
                'requirements'      : random.choice(['None', '', 'No experience needed']),
                'company_profile'   : random.choice(['', 'Small home based company']),
                'benefits'          : '',
                'employment_type'   : random.choice(['Part-time', None, 'Contract']),
                'required_experience': 'Not Applicable',
                'required_education': 'Unspecified',
                'salary_range'      : random.choice(['100000-500000', '50000-1000000', None]),
                'telecommuting'     : 1,
                'has_company_logo'  : 0,
                'has_questions'     : 0,
                'fraudulent'        : 1,
            })
        else:
            rows.append({
                'title'             : random.choice(REAL_TITLES),
                'description'       : random.choice(REAL_DESC),
                'requirements'      : 'Bachelor degree required. 3 plus years experience.',
                'company_profile'   : 'Leading multinational with global presence and strong culture.',
                'benefits'          : 'Health insurance, PF, Paid leaves',
                'employment_type'   : 'Full-time',
                'required_experience': random.choice(['Mid-Senior level', 'Entry level']),
                'required_education': random.choice(["Bachelor's Degree", "Master's Degree"]),
                'salary_range'      : random.choice(['60000-120000', '80000-150000']),
                'telecommuting'     : random.choice([0, 1]),
                'has_company_logo'  : 1,
                'has_questions'     : random.choice([0, 1]),
                'fraudulent'        : 0,
            })
    df = pd.DataFrame(rows)
    print("         Synthetic dataset created: " + str(len(df)) + " rows")

real_n = (df['fraudulent'] == 0).sum()
fake_n = (df['fraudulent'] == 1).sum()
print("         Real: " + str(real_n) + "  Fake: " + str(fake_n))

# ================================================================
# STEP 3: PREPROCESSING
# ================================================================
print("\n[STEP 3] Preprocessing...")

for col in ['title','description','requirements','company_profile','benefits']:
    if col in df.columns:
        df[col] = df[col].fillna('')

for col in ['employment_type','required_experience','required_education','salary_range']:
    if col in df.columns:
        df[col] = df[col].fillna('Unknown')

for col in ['telecommuting','has_company_logo','has_questions']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)

avail = [c for c in ['title','description','requirements','company_profile'] if c in df.columns]
df['combined_text'] = df[avail].apply(lambda x: ' '.join(x.astype(str)), axis=1)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\.\S+', ' url ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['combined_text'].apply(clean_text)
print("         Done. Combined columns: " + str(avail))

# ================================================================
# STEP 4: EDA CHARTS  ->  saved as 01_eda.png
# ================================================================
print("\n[STEP 4] Generating EDA chart...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('EDA - Fake Job Postings Dataset', fontsize=15, fontweight='bold')

counts = df['fraudulent'].value_counts().sort_index()
bars   = axes[0,0].bar(['Real (0)', 'Fake (1)'], counts.values,
                        color=['#2ecc71','#e74c3c'], edgecolor='white', width=0.5)
for bar, val in zip(bars, counts.values):
    axes[0,0].text(bar.get_x()+bar.get_width()/2,
                   bar.get_height()+max(counts)*0.01,
                   str(val) + '\n(' + str(round(val/len(df)*100,1)) + '%)',
                   ha='center', fontsize=11, fontweight='bold')
axes[0,0].set_title('Class Distribution', fontweight='bold')
axes[0,0].set_ylim(0, max(counts)*1.18)

if 'telecommuting' in df.columns:
    tc   = df.groupby('telecommuting')['fraudulent'].mean() * 100
    b2   = axes[0,1].bar(['Office','Remote'], tc.values,
                          color=['#3498db','#e67e22'], edgecolor='white', width=0.5)
    for bar, val in zip(b2, tc.values):
        axes[0,1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                       str(round(val,1))+'%', ha='center', fontsize=13, fontweight='bold')
    axes[0,1].set_title('Fraud Rate: Remote vs Office', fontweight='bold')
    axes[0,1].set_ylabel('Fraud Rate (%)')
    axes[0,1].set_ylim(0, max(tc)*1.3)

if 'has_company_logo' in df.columns:
    logo = df.groupby('has_company_logo')['fraudulent'].mean() * 100
    b3   = axes[1,0].bar(['No Logo','Has Logo'], logo.values,
                          color=['#e74c3c','#2ecc71'], edgecolor='white', width=0.5)
    for bar, val in zip(b3, logo.values):
        axes[1,0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                       str(round(val,1))+'%', ha='center', fontsize=13, fontweight='bold')
    axes[1,0].set_title('Fraud Rate: Logo Presence', fontweight='bold')
    axes[1,0].set_ylabel('Fraud Rate (%)')
    axes[1,0].set_ylim(0, max(logo)*1.3)

missing = (df.isnull().sum()/len(df)*100)
missing = missing[missing > 0].sort_values(ascending=False).head(8)
if len(missing) > 0:
    axes[1,1].barh(missing.index, missing.values, color='#9b59b6', edgecolor='white')
    axes[1,1].set_title('Missing Values (%)', fontweight='bold')
else:
    axes[1,1].text(0.5, 0.5, 'No Missing Values!', ha='center', va='center',
                   fontsize=16, color='green', fontweight='bold', transform=axes[1,1].transAxes)
    axes[1,1].set_title('Missing Values', fontweight='bold')

plt.tight_layout()
plt.savefig('01_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print("         Saved: 01_eda.png")

# ================================================================
# STEP 5: COMPONENT 1 - TEXT SCORE (NLP)
# ================================================================
print("\n[STEP 5] Training NLP text model (TF-IDF)...")

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2),
                         min_df=2, stop_words='english', sublinear_tf=True)
X_tfidf = tfidf.fit_transform(df['clean_text'])
y       = df['fraudulent'].values

idx = np.arange(len(df))
idx_train, idx_test, y_train, y_test = train_test_split(
    idx, y, test_size=0.2, random_state=42, stratify=y)

min_idx = np.where(y_train == 1)[0]
maj_idx = np.where(y_train == 0)[0]
min_up  = resample(min_idx, replace=True, n_samples=len(maj_idx), random_state=42)
bal_idx = np.concatenate([maj_idx, min_up])
np.random.shuffle(bal_idx)

X_tr     = X_tfidf[idx_train]
X_te     = X_tfidf[idx_test]
X_tr_bal = X_tr[bal_idx]
y_tr_bal = y_train[bal_idx]

lr_text = LogisticRegression(C=1.0, max_iter=500, random_state=42)
lr_text.fit(X_tr_bal, y_tr_bal)
df['text_score'] = lr_text.predict_proba(X_tfidf)[:, 1]

print("         NLP Test Accuracy : " + str(round(lr_text.score(X_te, y_test), 4)))
print("         Avg text score FAKE: " + str(round(df[df['fraudulent']==1]['text_score'].mean(), 4)))
print("         Avg text score REAL: " + str(round(df[df['fraudulent']==0]['text_score'].mean(), 4)))

# ================================================================
# STEP 6: COMPONENT 2 - METADATA SCORE
# ================================================================
print("\n[STEP 6] Computing metadata scores...")

def extract_metadata_score(row):
    score, reasons = 0.0, []
    cp = str(row.get('company_profile', '')).strip()
    if cp in ['', 'nan', 'None', 'Unknown']:
        score += 0.25; reasons.append('Missing company profile')
    if int(row.get('has_company_logo', 0)) == 0:
        score += 0.15; reasons.append('No company logo')
    if int(row.get('has_questions', 0)) == 0:
        score += 0.10; reasons.append('No screening questions')
    sal  = str(row.get('salary_range', ''))
    if sal not in ['', 'nan', 'Unknown', 'None']:
        nums = re.findall(r'\d+', sal.replace(',', ''))
        if nums:
            lo = int(nums[0])
            hi = int(nums[-1]) if len(nums) > 1 else lo
            if hi > 0 and (hi - lo) / max(hi, 1) > 0.8:
                score += 0.15; reasons.append('Unrealistically wide salary range')
    if str(row.get('employment_type', 'Unknown')) in ['Unknown','','nan','Other','None']:
        score += 0.10; reasons.append('Unspecified employment type')
    if str(row.get('required_education', '')) in ['Unspecified','','nan','Unknown','None']:
        score += 0.10; reasons.append('No education requirement')
    if int(row.get('telecommuting', 0)) == 1:
        score += 0.10; reasons.append('Remote job (higher risk)')
    return min(score, 1.0), reasons

res = df.apply(extract_metadata_score, axis=1)
df['metadata_score']   = [r[0] for r in res]
df['metadata_reasons'] = [r[1] for r in res]
print("         Avg metadata score FAKE: " + str(round(df[df['fraudulent']==1]['metadata_score'].mean(), 4)))
print("         Avg metadata score REAL: " + str(round(df[df['fraudulent']==0]['metadata_score'].mean(), 4)))

# ================================================================
# STEP 7: COMPONENT 3 - COMPANY VERIFICATION
# ================================================================
print("\n[STEP 7] Running company verification...")

FREE_EMAIL   = {'gmail.com','yahoo.com','hotmail.com','outlook.com','aol.com','ymail.com','rediffmail.com','live.com'}
TRUSTED_DOMS = {'microsoft.com','google.com','amazon.com','apple.com','meta.com',
                 'tcs.com','infosys.com','wipro.com','accenture.com','deloitte.com'}

def company_verification_score(row):
    score, reasons = 0.5, []
    text = str(row.get('description','')).lower() + ' ' + str(row.get('company_profile','')).lower()
    for domain in re.findall(r'[\w.+-]+@([\w-]+\.[\w.-]+)', text):
        if domain in FREE_EMAIL:
            score += 0.20; reasons.append('Free email: ' + domain)
        elif domain in TRUSTED_DOMS:
            score -= 0.25; reasons.append('Trusted domain: ' + domain)
    cp = str(row.get('company_profile', '')).strip()
    if cp in ['', 'nan', 'None']:
        score += 0.15; reasons.append('No company information')
    if re.search(r'https?://', text):
        score -= 0.10; reasons.append('Website present (positive)')
    else:
        score += 0.05; reasons.append('No website found')
    if int(row.get('has_company_logo', 0)) == 1:
        score -= 0.15; reasons.append('Has logo (positive)')
    else:
        score += 0.10; reasons.append('No logo (trust reduced)')
    return max(0.0, min(1.0, score)), reasons

res_c = df.apply(company_verification_score, axis=1)
df['company_score']   = [r[0] for r in res_c]
df['company_reasons'] = [r[1] for r in res_c]
print("         Avg company score FAKE: " + str(round(df[df['fraudulent']==1]['company_score'].mean(), 4)))
print("         Avg company score REAL: " + str(round(df[df['fraudulent']==0]['company_score'].mean(), 4)))

# ================================================================
# STEP 8: COMPONENT 4 - BEHAVIORAL PATTERN SCORE
# ================================================================
print("\n[STEP 8] Detecting behavioral fraud patterns...")

PATTERNS = {
    'urgency'   : (['urgent','immediately','apply now','instant','last chance'], 0.15),
    'income'    : (['earn','daily income','guaranteed income','make money','big money'], 0.25),
    'no_exp'    : (['no experience','no qualification','anyone can','no skill required'], 0.20),
    'channels'  : (['whatsapp','telegram','sms only','contact on phone'], 0.25),
    'wfh'       : (['work from home','home based','sit at home'], 0.08),
    'vague'     : (['simple work','easy work','copy paste','data entry','form filling'], 0.07),
}

def behavioral_fraud_score(text):
    t = str(text).lower()
    total, reasons, counts = 0.0, [], {}
    for cat, (kws, wt) in PATTERNS.items():
        matched = [k for k in kws if k in t]
        counts[cat] = len(matched)
        if matched:
            total += min(len(matched) * wt, wt)
            reasons.append(cat + ': ' + str(matched[:2]))
    return min(total, 1.0), reasons, counts

res_b = df['clean_text'].apply(behavioral_fraud_score)
df['behavior_score']   = [r[0] for r in res_b]
df['behavior_reasons'] = [r[1] for r in res_b]
df['behavior_counts']  = [r[2] for r in res_b]
print("         Avg behavior score FAKE: " + str(round(df[df['fraudulent']==1]['behavior_score'].mean(), 4)))
print("         Avg behavior score REAL: " + str(round(df[df['fraudulent']==0]['behavior_score'].mean(), 4)))

# ================================================================
# STEP 9: HYBRID FRAUDSCORE EQUATION
# ================================================================
print("\n[STEP 9] Computing hybrid FraudScore...")

ALPHA, BETA, GAMMA, DELTA = 0.35, 0.25, 0.20, 0.20
assert abs(ALPHA + BETA + GAMMA + DELTA - 1.0) < 1e-9, "Weights must sum to 1"

df['fraud_score'] = (ALPHA * df['text_score'] +
                     BETA  * df['metadata_score'] +
                     GAMMA * df['company_score'] +
                     DELTA * df['behavior_score'])
df['hybrid_pred'] = (df['fraud_score'] >= 0.5).astype(int)

print("         Equation: " + str(ALPHA) + "T + " + str(BETA) + "M + " + str(GAMMA) + "C + " + str(DELTA) + "B")
print("         Avg FraudScore FAKE: " + str(round(df[df['fraudulent']==1]['fraud_score'].mean(), 4)))
print("         Avg FraudScore REAL: " + str(round(df[df['fraudulent']==0]['fraud_score'].mean(), 4)))

fig, ax = plt.subplots(figsize=(10, 4))
for lbl, col, nm in [(0,'#2ecc71','Real'), (1,'#e74c3c','Fake')]:
    ax.hist(df[df['fraudulent']==lbl]['fraud_score'], bins=30,
            alpha=0.7, color=col, label=nm, edgecolor='white')
ax.axvline(0.5, color='navy', lw=2.5, ls='--', label='Threshold = 0.5')
ax.set_xlabel('Hybrid FraudScore'); ax.set_ylabel('Count')
ax.set_title('FraudScore Distribution: Fake vs Real', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('02_fraud_score.png', dpi=150)
plt.close()
print("         Saved: 02_fraud_score.png")

# ================================================================
# STEP 10: TRAIN ALL 6 MODELS & COMPARE
# ================================================================
print("\n[STEP 10] Training all models...")
print("-" * 65)

all_struct  = ['text_score','metadata_score','company_score','behavior_score','fraud_score']
extra_cols  = [c for c in ['telecommuting','has_company_logo','has_questions'] if c in df.columns]
all_struct += extra_cols

scaler      = StandardScaler()
struct_sc   = scaler.fit_transform(df[all_struct].values)
X_str_tr    = struct_sc[idx_train]
X_str_te    = struct_sc[idx_test]
X_str_bal   = X_str_tr[bal_idx]

def eval_m(name, model, X_te, y_te):
    yp    = model.predict(X_te)
    yprob = model.predict_proba(X_te)[:, 1]
    return {
        'Model'    : name,
        'Accuracy' : round(accuracy_score(y_te, yp), 4),
        'Precision': round(precision_score(y_te, yp, zero_division=0), 4),
        'Recall'   : round(recall_score(y_te, yp, zero_division=0), 4),
        'F1-Score' : round(f1_score(y_te, yp, zero_division=0), 4),
        'AUC-ROC'  : round(roc_auc_score(y_te, yprob), 4),
        '_m': model, '_x': X_te,
    }

records = []
for name, model, Xtr, Xte in [
    ("LR  Baseline (TF-IDF)",  LogisticRegression(C=1.0, max_iter=500, random_state=42),              X_tr_bal,  X_te),
    ("RF  Baseline (TF-IDF)",  RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),  X_tr_bal,  X_te),
    ("SVM Baseline (TF-IDF)",  SVC(kernel='linear', probability=True, random_state=42),               X_tr_bal,  X_te),
    ("LR  Hybrid   (Ours)",    LogisticRegression(C=1.0, max_iter=500, random_state=42),              X_str_bal, X_str_te),
    ("RF  Hybrid   (Ours)",    RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),  X_str_bal, X_str_te),
    ("GB  Hybrid   (Ours)",    GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42), X_str_bal, X_str_te),
]:
    model.fit(Xtr, y_tr_bal)
    r = eval_m(name, model, Xte, y_test)
    records.append(r)
    print("  " + r['Model'].ljust(35) + "| Acc=" + str(r['Accuracy']) +
          " F1=" + str(r['F1-Score']) + " AUC=" + str(r['AUC-ROC']))

if XGBOOST_OK:
    xgb = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                          eval_metric='logloss', random_state=42, verbosity=0)
    xgb.fit(X_str_bal, y_tr_bal)
    r = eval_m("XGB Hybrid (Ours)", xgb, X_str_te, y_test)
    records.append(r)
    print("  " + r['Model'].ljust(35) + "| Acc=" + str(r['Accuracy']) +
          " F1=" + str(r['F1-Score']) + " AUC=" + str(r['AUC-ROC']))

gb_h = [r['_m'] for r in records if 'GB' in r['Model']][0]

res_df = pd.DataFrame([{k:v for k,v in r.items() if not k.startswith('_')} for r in records])
res_df = res_df.sort_values('F1-Score', ascending=False).reset_index(drop=True)

print("\n" + "=" * 72)
print("  FINAL MODEL COMPARISON TABLE")
print("=" * 72)
print(res_df.to_string(index=False))

# ── Model comparison chart ──────────────────────────────────────
metrics = ['Accuracy','Precision','Recall','F1-Score','AUC-ROC']
fig, axes = plt.subplots(1, len(metrics), figsize=(22, 6))
fig.suptitle('All Models - All Metrics Comparison', fontsize=14, fontweight='bold')
pal = ['#95a5a6','#7f8c8d','#bdc3c7','#e74c3c','#2ecc71','#3498db','#f39c12']
for i, metric in enumerate(metrics):
    vals   = res_df[metric].values
    labels = res_df['Model'].values
    bars   = axes[i].barh(labels, vals, color=pal[:len(labels)], edgecolor='white')
    axes[i].set_xlim(0, 1.12)
    axes[i].set_title(metric, fontweight='bold')
    for bar, val in zip(bars, vals):
        axes[i].text(val+0.01, bar.get_y()+bar.get_height()/2,
                     str(round(val,3)), va='center', fontsize=8)
plt.tight_layout()
plt.savefig('03_model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n  Saved: 03_model_comparison.png")

# ── ROC Curves ─────────────────────────────────────────────────
plt.figure(figsize=(9, 7))
roc_pal    = ['#95a5a6','#7f8c8d','#bdc3c7','#e74c3c','#2ecc71','#3498db','#f39c12']
roc_styles = ['--','--','--','-','-','-','-']
for r, col, ls in zip(records, roc_pal[:len(records)], roc_styles[:len(records)]):
    fpr, tpr, _ = roc_curve(y_test, r['_m'].predict_proba(r['_x'])[:, 1])
    plt.plot(fpr, tpr, color=col, linestyle=ls, lw=2.5,
             label=r['Model'] + " (AUC=" + str(round(auc(fpr,tpr),3)) + ")")
plt.plot([0,1],[0,1],'k--',lw=1,alpha=0.5,label='Random')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - All Models', fontsize=13, fontweight='bold')
plt.legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig('04_roc_curves.png', dpi=150)
plt.close()
print("  Saved: 04_roc_curves.png")

# ── Confusion Matrix ────────────────────────────────────────────
y_pred = gb_h.predict(X_str_te)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Real','Fake'], yticklabels=['Real','Fake'],
            annot_kws={'size':18})
axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Actual')
axes[0].set_title('Confusion Matrix - GB Hybrid', fontweight='bold')
fi = gb_h.feature_importances_
si = np.argsort(fi)[::-1]
axes[1].bar(range(len(fi)), fi[si], color='#3498db', edgecolor='white')
axes[1].set_xticks(range(len(fi)))
axes[1].set_xticklabels([all_struct[i] for i in si], rotation=30, ha='right', fontsize=9)
axes[1].set_title('Feature Importance', fontweight='bold')
plt.tight_layout()
plt.savefig('05_confusion_importance.png', dpi=150)
plt.close()
print("  Saved: 05_confusion_importance.png")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Real','Fake']))

# ================================================================
# STEP 11: EXPLAINABILITY
# ================================================================
def generate_explanation(row, threshold=0.5):
    fs      = row['fraud_score']
    reasons = []
    if isinstance(row.get('metadata_reasons'), list):
        reasons += ['[METADATA]  ' + r for r in row['metadata_reasons']]
    if isinstance(row.get('company_reasons'), list):
        reasons += ['[COMPANY]   ' + r for r in row['company_reasons']]
    if isinstance(row.get('behavior_reasons'), list):
        reasons += ['[BEHAVIOR]  ' + r for r in row['behavior_reasons']]
    if row['text_score'] > 0.6:
        reasons.append('[NLP]       High text fraud probability: ' + str(round(row['text_score'],3)))
    return {
        'verdict'   : 'FAKE JOB DETECTED' if fs >= threshold else 'LIKELY REAL JOB',
        'risk'      : ('CRITICAL' if fs >= 0.80 else 'HIGH' if fs >= 0.65
                        else 'MEDIUM' if fs >= 0.50 else 'LOW'),
        'score'     : fs,
        'reasons'   : reasons[:8],
        'equation'  : ('FraudScore = ' + str(ALPHA) + 'x' + str(round(row['text_score'],3)) +
                       ' + ' + str(BETA) + 'x' + str(round(row['metadata_score'],3)) +
                       ' + ' + str(GAMMA) + 'x' + str(round(row['company_score'],3)) +
                       ' + ' + str(DELTA) + 'x' + str(round(row['behavior_score'],3)) +
                       ' = ' + str(round(fs,4)))
    }

print("\n" + "=" * 65)
print("  EXPLAINABILITY OUTPUT - SAMPLE PREDICTIONS")
print("=" * 65)
for lbl, sample, tag in [('FAKE', df[df['fraudulent']==1].iloc[0], '[FRAUD]'),
                           ('REAL', df[df['fraudulent']==0].iloc[0], '[LEGIT]')]:
    rep = generate_explanation(sample)
    print("\n  " + tag + " Sample: " + lbl)
    print("  " + "-"*60)
    print("  Verdict   : " + rep['verdict'])
    print("  Risk      : " + rep['risk'])
    print("  Equation  : " + rep['equation'])
    print("  Red Flags :")
    for r in rep['reasons']:
        print("    >> " + r)
    if not rep['reasons']:
        print("    >> No suspicious signals detected")

# ================================================================
# STEP 12: REAL-TIME PREDICTOR
# ================================================================
def predict_job_posting(
    title, description, company_profile='', requirements='',
    salary_range='', employment_type='Full-time',
    has_company_logo=1, has_questions=1, telecommuting=0,
    required_education="Bachelor's Degree", threshold=0.5
):
    row = {
        'title': title, 'description': description,
        'company_profile': company_profile, 'requirements': requirements,
        'salary_range': salary_range, 'employment_type': employment_type,
        'has_company_logo': has_company_logo, 'has_questions': has_questions,
        'telecommuting': telecommuting, 'required_education': required_education
    }
    clean         = clean_text(title + ' ' + description + ' ' + requirements + ' ' + company_profile)
    text_score    = float(lr_text.predict_proba(tfidf.transform([clean]))[0, 1])
    meta_sc, mr   = extract_metadata_score(row)
    comp_sc, cr   = company_verification_score(row)
    beh_sc, br, _ = behavioral_fraud_score(clean)
    fraud_sc      = ALPHA*text_score + BETA*meta_sc + GAMMA*comp_sc + DELTA*beh_sc

    n_feats = len(all_struct)
    sv_raw  = [text_score, meta_sc, comp_sc, beh_sc, fraud_sc,
               telecommuting, has_company_logo, has_questions][:n_feats]
    sv      = scaler.transform([sv_raw])
    ml_prob = float(gb_h.predict_proba(sv)[0, 1])
    final   = 0.6 * fraud_sc + 0.4 * ml_prob
    is_fake = final >= threshold
    risk    = ('CRITICAL' if final>=0.80 else 'HIGH' if final>=0.65
               else 'MEDIUM' if final>=0.50 else 'LOW')

    all_r = (['[META]     ' + r for r in mr] +
             ['[COMPANY]  ' + r for r in cr] +
             ['[BEHAVIOR] ' + r for r in br])
    if text_score > 0.6:
        all_r.append('[NLP]      High text fraud probability: ' + str(round(text_score,3)))

    sep = '=' * 65
    print('\n' + sep)
    print('  HYBRID FAKE JOB DETECTION SYSTEM - RESULT')
    print(sep)
    print('  Title      : ' + title)
    print('  ' + '-'*62)
    print('  VERDICT    : ' + ('>>> FAKE JOB DETECTED <<<' if is_fake else '>>> LIKELY REAL JOB <<<'))
    print('  Risk Level : ' + risk)
    print('  Final Score: ' + str(round(final,4)) + '  (threshold=' + str(threshold) + ')')
    print('  ' + '-'*62)
    print('  Components : Text=' + str(round(text_score,3)) +
          '  Meta=' + str(round(meta_sc,3)) +
          '  Co=' + str(round(comp_sc,3)) +
          '  Beh=' + str(round(beh_sc,3)))
    print('  Equation   : ' + str(ALPHA) + 'x' + str(round(text_score,3)) +
          '+' + str(BETA) + 'x' + str(round(meta_sc,3)) +
          '+' + str(GAMMA) + 'x' + str(round(comp_sc,3)) +
          '+' + str(DELTA) + 'x' + str(round(beh_sc,3)) +
          '=' + str(round(fraud_sc,4)))
    print('  ML Confirm : ' + str(round(ml_prob,4)))
    print('  ' + '-'*62)
    print('  Red Flags (' + str(len(all_r)) + '):')
    for r in all_r[:8]:
        print('    >> ' + r)
    if not all_r:
        print('    >> No red flags detected')
    print(sep + '\n')
    return {'is_fake': is_fake, 'final_score': final}

# ================================================================
# STEP 13: RUN TEST PREDICTIONS
# ================================================================
print("\n" + "=" * 65)
print("  RUNNING TEST PREDICTIONS")
print("=" * 65)

r1 = predict_job_posting(
    title             = "URGENT! Work From Home - Earn 5000 Daily!",
    description       = ("Make quick money from home. No experience needed. No interview. "
                         "Earn 10000 to 50000 daily. Contact us on WhatsApp immediately. "
                         "Urgent requirement. Anyone can apply. Guaranteed income."),
    company_profile   = "",
    requirements      = "No experience needed. Anyone can apply.",
    salary_range      = "10000-500000",
    employment_type   = "Part-time",
    has_company_logo  = 0,
    has_questions     = 0,
    telecommuting     = 1,
    required_education= "Unspecified"
)

r2 = predict_job_posting(
    title             = "Senior Software Engineer Python and Machine Learning",
    description       = ("We are seeking an experienced Python developer to join our AI team. "
                         "You will work on production ML pipelines and data engineering. "
                         "We offer competitive salary and health benefits."),
    company_profile   = "Microsoft is a global technology leader with 200000 employees worldwide.",
    requirements      = "5 years Python experience. Masters degree required.",
    salary_range      = "120000-180000",
    employment_type   = "Full-time",
    has_company_logo  = 1,
    has_questions     = 1,
    telecommuting     = 0,
    required_education= "Master's Degree"
)

# ================================================================
# FINAL SUMMARY
# ================================================================
print("=" * 65)
print("  ALL DONE!")
print("=" * 65)
print("  Test 1 (FAKE job) score: " + str(round(r1['final_score'],4)) +
      "  ->  " + ("CORRECTLY detected as FAKE" if r1['is_fake'] else "WRONG"))
print("  Test 2 (REAL job) score: " + str(round(r2['final_score'],4)) +
      "  ->  " + ("CORRECTLY detected as REAL" if not r2['is_fake'] else "WRONG"))
print("")
print("  Charts saved in this folder:")
print("    01_eda.png")
print("    02_fraud_score.png")
print("    03_model_comparison.png")
print("    04_roc_curves.png")
print("    05_confusion_importance.png")
print("=" * 65)
