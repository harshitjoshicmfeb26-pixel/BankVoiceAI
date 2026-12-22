// DOM Elements Binding
const savingsBalanceEl = document.getElementById('savings-balance');
const checkingBalanceEl = document.getElementById('checking-balance');
const fdAmountEl = document.getElementById('fd-amount');
const fdTenureEl = document.getElementById('fd-tenure');
const fdRateEl = document.getElementById('fd-rate');
const fdMaturityEl = document.getElementById('fd-maturity');
const fdStatusEl = document.getElementById('fd-status');
const transactionsBody = document.getElementById('transactions-body');
const apiStatusEl = document.getElementById('api-status');

// Visibility state for account balances
const balancesVisible = {
    'savings-balance': false,
    'checking-balance': false,
    'fd-amount': false
};

// Voice assistant DOM elements
const micBtn = document.getElementById('mic-btn');
const micIcon = document.getElementById('mic-icon');
const micContainer = micBtn.parentElement;
const micHintText = document.getElementById('mic-hint-text');

const chatDisplay = document.getElementById('chat-display');

// Authentication DOM elements
const authContainer = document.getElementById('auth-container');
const dashboardContainer = document.getElementById('dashboard-container');
const userProfile = document.getElementById('user-profile');
const loggedUserName = document.getElementById('logged-user-name');
const logoutBtn = document.getElementById('logout-btn');

const tabLoginBtn = document.getElementById('tab-login-btn');
const tabRegisterBtn = document.getElementById('tab-register-btn');
const loginFormPanel = document.getElementById('login-form-panel');
const registerFormPanel = document.getElementById('register-form-panel');

const loginForm = document.getElementById('login-form');
const registerForm = document.getElementById('register-form');

const voiceLoginBtn = document.getElementById('voice-login-btn');
const voiceLoginMicWrapper = voiceLoginBtn.parentElement;
const voiceLoginStatus = document.getElementById('voice-login-status');

const dictatePassphraseBtn = document.getElementById('dictate-passphrase-btn');

// Face Recognition DOM Elements
const faceLoginUsername = document.getElementById('face-login-username');
const faceLoginUsernameGroup = document.getElementById('face-login-username-group');
const faceUsernameMicBtn = document.getElementById('face-username-mic-btn');
const faceUsernameConfirm = document.getElementById('face-username-confirm');
const faceUsernameConfirmText = document.getElementById('face-username-confirm-text');
const faceUsernameYesBtn = document.getElementById('face-username-yes-btn');
const faceUsernameNotYouBtn = document.getElementById('face-username-not-you-btn');
const rememberedUserBanner = document.getElementById('remembered-user-banner');
const rememberedUserLabel = document.getElementById('remembered-user-label');
const rememberedNotYouBtn = document.getElementById('remembered-not-you-btn');
const faceLoginCameraContainer = document.getElementById('face-login-camera-container');
const faceLoginVideo = document.getElementById('face-login-video');
const faceLoginCanvas = document.getElementById('face-login-canvas');
const faceLoginCameraToggleBtn = document.getElementById('face-login-camera-toggle-btn');
const faceLoginCaptureBtn = document.getElementById('face-login-capture-btn');
const faceLoginStatus = document.getElementById('face-login-status');

const faceRegisterCameraContainer = document.getElementById('face-register-camera-container');
const faceRegisterVideo = document.getElementById('face-register-video');
const faceRegisterCanvas = document.getElementById('face-register-canvas');
const faceRegisterCameraToggleBtn = document.getElementById('face-register-camera-toggle-btn');
const faceRegisterCaptureBtn = document.getElementById('face-register-capture-btn');
const faceRegisterStatus = document.getElementById('face-register-status');

let faceLoginStream = null;
let faceRegisterStream = null;
let capturedFaceBase64 = null; // Holds the base64 face snapshot for registration


// MPIN secure entry UI elements
const mpinInputWrapper = document.getElementById('mpin-input-wrapper');
const typeMpinInput = document.getElementById('type-mpin-input');
const mpinSubmitBtn = document.getElementById('mpin-submit-btn');
const mpinCancelBtn = document.getElementById('mpin-cancel-btn');
// PDF Statement Modal elements
const statementModal = document.getElementById('statement-modal');
const statementModalBtn = document.getElementById('statement-modal-btn');
const closeStatementModalBtn = document.getElementById('close-statement-modal');
const cancelStatementBtn = document.getElementById('cancel-statement-btn');
const statementForm = document.getElementById('statement-form');
const dateRangeInputs = document.getElementById('date-range-inputs');
const statementStartDate = document.getElementById('statement-start-date');
const statementEndDate = document.getElementById('statement-end-date');

// App Session State variables
let recognition = null;
let activeSpeechMode = 'assistant'; // 'assistant', 'login', 'dictate', 'voice2fa', 'dictate_reset_voice', 'face_username'
let isFaceUsernameRecording = false;
let pendingSpokenUsernameConfirm = false;
let isRecording = false;
let isVoiceLoginRecording = false;
let isDictateRecording = false;
let isVoice2FARecording = false;
let isResetVoiceRecording = false;
let pending2FAUser = null;
let currentUser = null; // Session details { username, name }

async function fetchWithAuth(url, options = {}) {
    const token = sessionStorage.getItem('accessToken');
    options.headers = options.headers || {};
    if (token) {
        options.headers['Authorization'] = `Bearer ${token}`;
    }
    const response = await fetch(url, options);
    if (response.status === 401) {
        alert("Your session has expired or is invalid. Logging out.");
        logoutUser();
        throw new Error("Unauthorized");
    }
    return response;
}

let selectedLanguage = localStorage.getItem('appLanguage') || 'en-IN';

// Dictionary mapping selector query to translation key
const elementSelectors = {
    '#tab-login-btn': 'tab-login-btn',
    '#tab-register-btn': 'tab-register-btn',
    'label[for="login-username"]': 'login-username-label',
    'label[for="login-password"]': 'login-password-label',
    '#login-form .auth-submit-btn': 'login-btn-text',
    '.voice-login-section h4': 'voice-login-title',
    '.voice-login-hint': 'voice-login-hint',
    'label[for="voice-login-username"]': 'voice-username-label',
    'label[for="register-name"]': 'register-name-label',
    'label[for="register-username"]': 'register-username-label',
    'label[for="register-password"]': 'register-password-label',
    '#register-password-hint': 'register-password-hint',
    '#reset-password-hint': 'reset-password-hint',
    'label[for="register-mpin"]': 'register-mpin-label',
    'label[for="register-passphrase"]': 'register-passphrase-label',
    'label[for="register-question"]': 'register-question-label',
    'label[for="register-answer"]': 'register-answer-label',
    '#register-form .auth-submit-btn': 'register-btn-text',
    '.balance-card .card-header h2': 'dashboard-balances-title',
    '.balance-item:nth-child(1) .balance-label': 'dashboard-savings-label',
    '.balance-item:nth-child(2) .balance-label': 'dashboard-checking-label',
    '.fd-card .card-header h2': 'dashboard-fd-title',
    '.fd-main-details .fd-label': 'dashboard-fd-principal-label',
    '.fd-details-grid .fd-detail:nth-child(1) .fd-detail-label': 'dashboard-fd-tenure-label',
    '.fd-details-grid .fd-detail:nth-child(2) .fd-detail-label': 'dashboard-fd-rate-label',
    '.fd-details-grid .fd-detail:nth-child(3) .fd-detail-label': 'dashboard-fd-maturity-label',
    '.fd-details-grid .fd-detail:nth-child(4) .fd-detail-label': 'dashboard-fd-status-label',
    '.transfer-card .card-header h2': 'dashboard-transfer-title',
    'label[for="payment-recipient"]': 'dashboard-transfer-recipient',
    'label[for="payment-source"]': 'dashboard-transfer-source',
    'label[for="payment-amount"]': 'dashboard-transfer-amount',
    'label[for="payment-mpin"]': 'dashboard-transfer-mpin',
    '.history-card .card-header h2': 'dashboard-history-title',
    '#payment-recipient option[value=""]': 'option-select-recipient',
    '#payment-source option[value="savings"]': 'option-savings',
    '#payment-source option[value="checking"]': 'option-checking',
    '#register-question option[value=""]': 'option-select-question',
    '#dashboard-payment-form button[type="submit"]': 'dashboard-transfer-btn-text',
    '#text-tab-dashboard': 'tab-dashboard',
    '#text-tab-analytics': 'tab-analytics',
    '#text-tab-voice': 'tab-voice',
    '#text-tab-knowledge': 'tab-knowledge',
    '#lbl-voice-mic-header': 'voice-mic-header',
    '#lbl-voice-transactions-title': 'voice-transactions-title',
    '#lbl-filter-duration': 'filter-duration',
    '#lbl-filter-category': 'filter-category',
    '#lbl-filter-type': 'filter-type',
    '#lbl-metric-income': 'metric-income',
    '#lbl-metric-expense': 'metric-expense',
    '#lbl-metric-savings': 'metric-savings',
    '#lbl-metric-count': 'metric-count',
    '#lbl-chart-spending-trend': 'chart-spending-trend',
    '#lbl-chart-spending-category': 'chart-spending-category',
    '#lbl-chart-income-vs-expense': 'chart-income-vs-expense',
    '#lbl-k-card-title1': 'k-card-title1',
    '#lbl-k-card-desc1': 'k-card-desc1',
    '#lbl-k-card-title2': 'k-card-title2',
    '#lbl-k-card-desc2': 'k-card-desc2',
    '#lbl-k-card-title3': 'k-card-title3',
    '#lbl-k-card-desc3': 'k-card-desc3',
    '#lbl-k-prompts-title': 'k-prompts-title',
    '#lbl-k-prompts-intro': 'k-prompts-intro',
    '#lbl-k-cat-account': 'k-cat-account',
    '#lbl-k-cat-transfer': 'k-cat-transfer',
    '#lbl-k-cat-fd': 'k-cat-fd',
    '#lbl-k-cat-multilingual': 'k-cat-multilingual',
    '#btn-k-prompt-sbal': 'btn-k-prompt-sbal',
    '#btn-k-prompt-ledger': 'btn-k-prompt-ledger',
    '#btn-k-prompt-cbal': 'btn-k-prompt-cbal',
    '#btn-k-prompt-send-alice': 'btn-k-prompt-send-alice',
    '#btn-k-prompt-send-bob': 'btn-k-prompt-send-bob',
    '#btn-k-prompt-fd-details': 'btn-k-prompt-fd-details',
    '#btn-k-prompt-fd-rates': 'btn-k-prompt-fd-rates',
    '#lbl-k-support-title': 'k-support-title',
    '#lbl-k-support-intro': 'k-support-intro',
    '#lbl-k-query-label': 'k-query-label',
    '#btn-k-submit': 'btn-k-submit',
    '#lbl-k-response-title': 'lbl-k-response-title',
    '#lbl-th-date1': 'th-date',
    '#lbl-th-desc1': 'th-desc',
    '#lbl-th-cat1': 'th-cat',
    '#lbl-th-type1': 'th-type',
    '#lbl-th-amount1': 'th-amount',
    '#lbl-th-date2': 'th-date',
    '#lbl-th-desc2': 'th-desc',
    '#lbl-th-cat2': 'th-cat',
    '#lbl-th-type2': 'th-type',
    '#lbl-th-amount2': 'th-amount',
    '#payment-modal-title': 'payment-modal-title',
    '#lbl-payment-face-mpin': 'dashboard-transfer-mpin',
    '#payment-face-approve-btn': 'payment-approve-btn',
    '#payment-face-try-again-btn': 'payment-try-again-btn',
    '#payment-face-mpin-fallback-btn': 'payment-use-mpin-btn',
    '#payment-face-cancel-btn': 'payment-cancel-btn',
    '#text-read-payment-details': 'setting-read-payment-details'
};

const placeholderSelectors = {
    '#login-username': 'placeholder-login-username',
    '#login-password': 'placeholder-login-password',
    '#voice-login-username': 'placeholder-voice-login-username',
    '#register-name': 'placeholder-register-name',
    '#register-username': 'placeholder-register-username',
    '#register-password': 'placeholder-register-password',
    '#register-mpin': 'placeholder-register-mpin',
    '#register-passphrase': 'placeholder-register-passphrase',
    '#register-answer': 'placeholder-register-answer',
    '#reset-username': 'placeholder-reset-username',
    '#reset-answer': 'placeholder-reset-answer',
    '#reset-new-password': 'placeholder-reset-new-password',
    '#reset-voice-answer': 'placeholder-reset-voice-answer',
    '#reset-voice-passphrase': 'placeholder-reset-voice-passphrase',
    '#k-query-input': 'placeholder-k-query-input'
};

const translations = {
    'en-IN': {
        'tab-login-btn': 'Secure Login',
        'tab-register-btn': 'Create Account',
        'login-username-label': '<i class="fa-solid fa-user"></i> Username',
        'login-password-label': '<i class="fa-solid fa-lock"></i> Password',
        'login-btn-text': 'Access Accounts',
        'voice-login-title': 'Voice Passphrase Login',
        'voice-login-hint': 'Enter username and tap mic to speak your passphrase',
        'voice-username-label': '<i class="fa-solid fa-user-tag"></i> Username (Optional)',
        'register-name-label': '<i class="fa-solid fa-signature"></i> Full Name',
        'register-username-label': '<i class="fa-solid fa-circle-user"></i> Choose Username',
        'register-password-label': '<i class="fa-solid fa-key"></i> Choose Password',
        'register-mpin-label': '<i class="fa-solid fa-shield-halved"></i> Set MPIN (4 Digits)',
        'register-passphrase-label': '<i class="fa-solid fa-microphone-lines"></i> Voice Passphrase',
        'register-question-label': '<i class="fa-solid fa-circle-question"></i> Security Question',
        'register-answer-label': '<i class="fa-solid fa-pen"></i> Security Answer',
        'register-btn-text': 'Register Account',
        'dashboard-balances-title': 'Account Balances',
        'dashboard-savings-label': 'Savings Account',
        'dashboard-checking-label': 'Current Account',
        'dashboard-fd-title': 'Recent Fixed Deposit',
        'dashboard-fd-principal-label': 'Principal Amount',
        'dashboard-fd-tenure-label': 'Tenure',
        'dashboard-fd-rate-label': 'Interest Rate',
        'dashboard-fd-maturity-label': 'Maturity Date',
        'dashboard-fd-status-label': 'Status',
        'dashboard-transfer-title': 'Quick Transfer',
        'dashboard-transfer-recipient': '<i class="fa-solid fa-user"></i> Recipient',
        'dashboard-transfer-source': '<i class="fa-solid fa-wallet"></i> Pay From',
        'dashboard-transfer-amount': '<i class="fa-solid fa-indian-rupee-sign"></i> Amount',
        'dashboard-transfer-mpin': '<i class="fa-solid fa-lock"></i> 4-Digit MPIN',
        'dashboard-history-title': 'Recent Transactions',
        'dashboard-transfer-btn-text': '<i class="fa-solid fa-paper-plane"></i> Send Payment',
        'mic-hint-ready': 'Tap the microphone to speak a banking command',
        'mic-hint-listening': 'Listening... Speak now.',
        'placeholder-login-username': 'Enter username (e.g. alice)',
        'placeholder-login-password': 'Enter password (e.g. password123)',
        'placeholder-voice-login-username': 'Enter username (e.g. alice)',
        'placeholder-register-name': 'Enter full name',
        'placeholder-register-username': 'Choose a unique username',
        'placeholder-register-password': 'Choose password',
        'placeholder-register-mpin': 'Enter 4-digit PIN',
        'placeholder-register-passphrase': 'e.g. open sesame',
        'placeholder-register-answer': 'Enter your answer',
        'placeholder-reset-username': 'Enter username (e.g. alice)',
        'placeholder-reset-answer': 'Enter your answer',
        'placeholder-reset-new-password': 'Enter new password',
        'placeholder-reset-voice-answer': 'Enter your answer',
        'placeholder-reset-voice-passphrase': 'Type or tap mic to speak passphrase',
        'option-select-recipient': 'Select Recipient',
        'option-savings': 'Savings',
        'option-checking': 'Current',
        'option-select-question': 'Select a security question',
        'tab-dashboard': 'Dashboard',
        'tab-analytics': 'Analytics & Insights',
        'filter-duration': 'Duration',
        'filter-category': 'Category',
        'filter-type': 'Transaction Type',
        'metric-income': 'Total Income',
        'metric-expense': 'Total Spending',
        'metric-savings': 'Net Savings',
        'metric-count': 'Transactions',
        'chart-spending-trend': 'Spending Trend Over Time',
        'chart-spending-category': 'Spending by Category',
        'chart-income-vs-expense': 'Income vs Expenses Comparison',
        'tab-voice': 'Voice Transaction',
        'tab-knowledge': 'Knowledge Base',
        'voice-mic-header': 'Voice Control',
        'voice-transactions-title': 'Voice Transactions Ledger',
        'k-card-title1': 'Transaction Security',
        'k-card-desc1': 'All payments require your unique 4-digit MPIN. Never share your MPIN or passwords with anyone. To add a layer of safety, register your unique voice biometric print.',
        'k-card-title2': 'Limits & Rules',
        'k-card-desc2': 'Savings accounts have a daily voice transfer limit of ₹50,000. Fixed deposit interest rates range from 6.5% to 7.8% depending on the lock-in tenure.',
        'k-card-title3': 'Voice Commands Guide',
        'k-card-desc3': 'NidhiVani AI uses advanced LangGraph routing to parse natural spoken commands. Try speaking in English, Hindi, or Marathi directly.',
        'k-prompts-title': 'Example Voice Prompts',
        'k-prompts-intro': 'Click on any of the example commands below to try it out in the Voice Assistant panel:',
        'k-cat-account': 'Account & Balance',
        'k-cat-transfer': 'Money Transfers',
        'k-cat-fd': 'Fixed Deposits',
        'k-cat-multilingual': 'Multilingual Examples',
        'btn-k-prompt-sbal': '"What is my savings account balance?"',
        'btn-k-prompt-ledger': '"Show my recent transaction ledger"',
        'btn-k-prompt-cbal': '"Check my Current account balance"',
        'btn-k-prompt-send-alice': '"Send ₹200 to Alice Smith from savings"',
        'btn-k-prompt-send-bob': '"Transfer ₹1500 to Bob Jones from Current"',
        'btn-k-prompt-fd-details': '"Show my fixed deposit details"',
        'btn-k-prompt-fd-rates': '"What are the latest FD interest rates?"',
        'k-support-title': 'Support Desk',
        'k-support-intro': 'Have questions about interest rates, banking policies, or branch hours? Ask our support specialist below:',
        'k-query-label': '<i class="fa-solid fa-pen"></i> Type your question',
        'btn-k-submit': '<i class="fa-solid fa-paper-plane"></i> Submit Inquiry',
        'lbl-k-response-title': 'Support Specialist Response:',
        'placeholder-k-query-input': 'e.g. What are the branch timings? Do you offer loans?',
        'th-date': 'Date',
        'th-desc': 'Description',
        'th-cat': 'Category',
        'th-type': 'Type',
        'th-amount': 'Amount',
        'payment-modal-title': 'Approve Payment',
        'payment-approve-btn': '<i class="fa-solid fa-check"></i> Approve',
        'payment-try-again-btn': '<i class="fa-solid fa-rotate-right"></i> Try again',
        'payment-use-mpin-btn': 'Use MPIN instead',
        'payment-cancel-btn': 'Cancel',
        'pm-summary': 'Rs {amount} -> {recipient}',
        'pm-starting-camera': 'Starting camera...',
        'pm-hold-still': 'Verifying your face... Please hold still.',
        'pm-enter-mpin-first': 'Enter your MPIN, then look at the camera',
        'pm-invalid-mpin': 'Please enter a valid 4-digit MPIN.',
        'pm-camera-unavailable': 'Camera unavailable. Please use your MPIN instead.',
        'pm-service-unavailable': 'Face approval is unavailable right now. Please use your MPIN.',
        'pm-expired': 'This transfer request expired. Please ask again.',
        'pm-submitting': 'Verifying approval...',
        'pm-dark': 'Too dark. Please turn on a light and face it.',
        'pm-mpin-fallback-notice': 'Please enter your 4-digit MPIN to complete this transfer.',
        'pm-reason-over-per-tx': 'MPIN needed for payments above Rs {face_only_max}.',
        'pm-reason-over-rolling-cap': 'MPIN needed: you have used Rs {rolling_total} of your Rs {face_only_cap} face-only limit in the last 24 hours.',
        'pm-countdown': 'Approving Rs {amount} to {recipient} in {seconds}...',
        'pm-done-summary': 'Done. Rs {amount} sent to {recipient}.',
        'pm-screen-sent': 'Rs {amount} sent to {recipient}.',
        'pm-cancelled-retry': 'Cancelled.',
        'pm-cue-open-private': 'Please check the screen.',
        'pm-cue-done-private': 'Payment done.',
        'pm-cue-cancelled-private': 'Cancelled.',
        'pm-cue-open-aloud': 'Rs {amount} to {recipient}. Shall I send it?',
        'pm-say-yes-status': 'Say yes / haan / ho to send, or no to cancel.',
        'pm-listening-prefix': 'Listening...',
        'pm-no-confirmation': 'No confirmation received. Payment cancelled.',
        'setting-read-payment-details': 'Read amounts aloud',
        'register-password-hint': 'At least 8 characters. Avoid common passwords and your name.',
        'reset-password-hint': 'At least 8 characters. Avoid common passwords and your name.'
    },
    'hi-IN': {
        'tab-login-btn': 'सुरक्षित लॉगिन',
        'tab-register-btn': 'खाता बनाएं',
        'login-username-label': '<i class="fa-solid fa-user"></i> उपयोगकर्ता नाम (Username)',
        'login-password-label': '<i class="fa-solid fa-lock"></i> पासवर्ड',
        'login-btn-text': 'खाता एक्सेस करें',
        'voice-login-title': 'आवाज पासफ़्रेज़ लॉगिन',
        'voice-login-hint': 'उपयोगकर्ता नाम दर्ज करें और पासफ़्रेज़ बोलने के लिए माइक दबाएं',
        'voice-username-label': '<i class="fa-solid fa-user-tag"></i> उपयोगकर्ता नाम (वैकल्पिक)',
        'register-name-label': '<i class="fa-solid fa-signature"></i> पूरा नाम',
        'register-username-label': '<i class="fa-solid fa-circle-user"></i> उपयोगकर्ता नाम चुनें',
        'register-password-label': '<i class="fa-solid fa-key"></i> पासवर्ड चुनें',
        'register-mpin-label': '<i class="fa-solid fa-shield-halved"></i> एमपीआईएन सेट करें (4 अंक)',
        'register-passphrase-label': '<i class="fa-solid fa-microphone-lines"></i> आवाज पासफ़्रेज़',
        'register-question-label': '<i class="fa-solid fa-circle-question"></i> सुरक्षा प्रश्न',
        'register-answer-label': '<i class="fa-solid fa-pen"></i> सुरक्षा उत्तर',
        'register-btn-text': 'खाता पंजीकृत करें',
        'dashboard-balances-title': 'खाता शेष (Balances)',
        'dashboard-savings-label': 'बचत खाता (Savings)',
        'dashboard-checking-label': 'चालू खाता (Current)',
        'dashboard-fd-title': 'हालिया सावधि जमा (FD)',
        'dashboard-fd-principal-label': 'मूलधन राशि',
        'dashboard-fd-tenure-label': 'अवधि (Tenure)',
        'dashboard-fd-rate-label': 'ब्याज दर',
        'dashboard-fd-maturity-label': 'परिपक्वता तिथि',
        'dashboard-fd-status-label': 'स्थिति (Status)',
        'dashboard-transfer-title': 'त्वरित हस्तांतरण',
        'dashboard-transfer-recipient': '<i class="fa-solid fa-user"></i> प्राप्तकर्ता',
        'dashboard-transfer-source': '<i class="fa-solid fa-wallet"></i> भुगतान खाता',
        'dashboard-transfer-amount': '<i class="fa-solid fa-indian-rupee-sign"></i> राशि (Amount)',
        'dashboard-transfer-mpin': '<i class="fa-solid fa-lock"></i> 4-अंकीय एमपीआईएन',
        'dashboard-history-title': 'हाल के लेन-देन',
        'dashboard-transfer-btn-text': '<i class="fa-solid fa-paper-plane"></i> भुगतान भेजें',
        'mic-hint-ready': 'बैंकिंग कमांड बोलने के लिए माइक्रोफ़ोन दबाएं',
        'mic-hint-listening': 'सुन रहा हूँ... अब बोलें.',
        'placeholder-login-username': 'उपयोगकर्ता नाम दर्ज करें (उदा. alice)',
        'placeholder-login-password': 'पासवर्ड दर्ज करें (उदा. password123)',
        'placeholder-voice-login-username': 'उपयोगकर्ता नाम दर्ज करें (उदा. alice)',
        'placeholder-register-name': 'पूरा नाम दर्ज करें',
        'placeholder-register-username': 'अनोखा उपयोगकर्ता नाम चुनें',
        'placeholder-register-password': 'पासवर्ड चुनें',
        'placeholder-register-mpin': '4-अंकीय पिन दर्ज करें',
        'placeholder-register-passphrase': 'उदा. open sesame',
        'placeholder-register-answer': 'अपना उत्तर दर्ज करें',
        'placeholder-reset-username': 'उपयोगकर्ता नाम दर्ज करें (उदा. alice)',
        'placeholder-reset-answer': 'अपना उत्तर दर्ज करें',
        'placeholder-reset-new-password': 'नया पासवर्ड दर्ज करें',
        'placeholder-reset-voice-answer': 'अपना उत्तर दर्ज करें',
        'placeholder-reset-voice-passphrase': 'पासफ़्रेज़ टाइप करें या माइक दबाकर बोलें',
        'option-select-recipient': 'प्राप्तकर्ता चुनें',
        'option-savings': 'बचत (Savings)',
        'option-checking': 'चालू (Current)',
        'option-select-question': 'सुरक्षा प्रश्न चुनें',
        'tab-dashboard': 'डैशबोर्ड',
        'tab-analytics': 'विश्लेषण और अंतर्दृष्टि',
        'filter-duration': 'अवधि',
        'filter-category': 'श्रेणी',
        'filter-type': 'लेन-देन प्रकार',
        'metric-income': 'कुल आय',
        'metric-expense': 'कुल खर्च',
        'metric-savings': 'शुद्ध बचत',
        'metric-count': 'लेन-देन',
        'chart-spending-trend': 'समय के साथ खर्च का चलन',
        'chart-spending-category': 'श्रेणी के अनुसार खर्च',
        'chart-income-vs-expense': 'आय बनाम खर्च तुलना',
        'tab-voice': 'आवाज लेनदेन',
        'tab-knowledge': 'ज्ञान केंद्र',
        'voice-mic-header': 'आवाज नियंत्रण',
        'voice-transactions-title': 'आवाज लेनदेन बही',
        'k-card-title1': 'लेन-देन सुरक्षा',
        'k-card-desc1': 'सभी भुगतानों के लिए आपके अद्वितीय 4-अंकीय एमपीआईएन की आवश्यकता होती है। अपना एमपीआईएन या पासवर्ड कभी किसी के साथ साझा न करें। सुरक्षा की एक परत जोड़ने के लिए, अपना अनूठा वॉयस बायोमेट्रिक प्रिंट पंजीकृत करें।',
        'k-card-title2': 'सीमाएं और नियम',
        'k-card-desc2': 'बचत खातों में दैनिक वॉयस ट्रांसफर सीमा ₹50,000 है। लॉक-इन अवधि के आधार पर सावधि जमा ब्याज दरें 6.5% से 7.8% तक होती हैं।',
        'k-card-title3': 'आवाज कमांड गाइड',
        'k-card-desc3': 'निधिवानी एआई प्राकृतिक बोली जाने वाली कमांड को पार्स करने के लिए उन्नत लैनग्राफ रूटिंग का उपयोग करता है। सीधे अंग्रेजी, हिंदी या मराठी में बोलने का प्रयास करें।',
        'k-prompts-title': 'उदाहरण वॉयस प्रॉम्प्ट',
        'k-prompts-intro': 'वॉयस असिस्टेंट पैनल में इसे आज़माने के लिए नीचे दिए गए किसी भी उदाहरण कमांड पर क्लिक करें:',
        'k-cat-account': 'खाता और शेष राशि',
        'k-cat-transfer': 'पैसे ट्रांसफर',
        'k-cat-fd': 'सावधि जमा',
        'k-cat-multilingual': 'बहुभाषी उदाहरण',
        'btn-k-prompt-sbal': '"मेरे बचत खाते का बैलेंस बताओ"',
        'btn-k-prompt-ledger': '"मेरा हालिया लेनदेन बही दिखाओ"',
        'btn-k-prompt-cbal': '"मेरे चालू खाते का बैलेंस जांचें"',
        'btn-k-prompt-send-alice': '"बचत से एलिस स्मिथ को ₹200 भेजें"',
        'btn-k-prompt-send-bob': '"चालू से बॉब जोन्स को ₹1500 ट्रांसफर करें"',
        'btn-k-prompt-fd-details': '"मेरे सावधि जमा विवरण दिखाएं"',
        'btn-k-prompt-fd-rates': '"नवीनतम एफडी ब्याज दरें क्या हैं?"',
        'k-support-title': 'सहायता डेस्क',
        'k-support-intro': 'ब्याज दरों, बैंकिंग नीतियों, या शाखा के समय के बारे में प्रश्न हैं? नीचे हमारे सहायता विशेषज्ञ से पूछें:',
        'k-query-label': '<i class="fa-solid fa-pen"></i> अपना प्रश्न टाइप करें',
        'btn-k-submit': '<i class="fa-solid fa-paper-plane"></i> पूछताछ जमा करें',
        'lbl-k-response-title': 'सहायता विशेषज्ञ प्रतिक्रिया:',
        'placeholder-k-query-input': 'उदा. शाखा का समय क्या है? क्या आप ऋण प्रदान करते हैं?',
        'th-date': 'दिनांक',
        'th-desc': 'विवरण',
        'th-cat': 'श्रेणी',
        'th-type': 'प्रकार',
        'th-amount': 'राशि',
        'payment-modal-title': 'भुगतान स्वीकृत करें',
        'payment-approve-btn': '<i class="fa-solid fa-check"></i> स्वीकृत करें',
        'payment-try-again-btn': '<i class="fa-solid fa-rotate-right"></i> फिर से प्रयास करें',
        'payment-use-mpin-btn': 'इसके बजाय MPIN उपयोग करें',
        'payment-cancel-btn': 'रद्द करें',
        'pm-summary': 'Rs {amount} -> {recipient}',
        'pm-starting-camera': 'कैमरा शुरू हो रहा है...',
        'pm-hold-still': 'चेहरे की पुष्टि हो रही है... कृपया स्थिर रहें।',
        'pm-enter-mpin-first': 'अपना MPIN दर्ज करें, फिर कैमरे की ओर देखें',
        'pm-invalid-mpin': 'कृपया मान्य 4-अंकीय MPIN दर्ज करें।',
        'pm-camera-unavailable': 'कैमरा उपलब्ध नहीं है। कृपया अपने MPIN का उपयोग करें।',
        'pm-service-unavailable': 'फेस स्वीकृति अभी उपलब्ध नहीं है। कृपया अपने MPIN का उपयोग करें।',
        'pm-expired': 'यह स्थानांतरण अनुरोध समाप्त हो गया है। कृपया फिर से पूछें।',
        'pm-submitting': 'स्वीकृति की पुष्टि हो रही है...',
        'pm-dark': 'बहुत अंधेरा है। कृपया रोशनी चालू करें और सामने देखें।',
        'pm-mpin-fallback-notice': 'कृपया इस स्थानांतरण को पूरा करने के लिए अपना 4-अंकीय MPIN दर्ज करें।',
        'pm-reason-over-per-tx': 'Rs {face_only_max} से अधिक के भुगतान के लिए MPIN आवश्यक है।',
        'pm-reason-over-rolling-cap': 'MPIN आवश्यक है: आपने पिछले 24 घंटों में अपनी Rs {face_only_cap} की फेस-ओनली सीमा में से Rs {rolling_total} का उपयोग किया है।',
        'pm-countdown': '{recipient} को Rs {amount} की स्वीकृति {seconds} सेकंड में...',
        'pm-done-summary': 'पूर्ण। {recipient} को Rs {amount} भेजे गए।',
        'pm-screen-sent': '{recipient} को Rs {amount} भेजे गए।',
        'pm-cancelled-retry': 'रद्द कर दिया गया।',
        'pm-cue-open-private': 'कृपया स्क्रीन देखें।',
        'pm-cue-done-private': 'भुगतान पूरा हुआ।',
        'pm-cue-cancelled-private': 'रद्द कर दिया गया।',
        'pm-cue-open-aloud': '{recipient} को Rs {amount} भेजूं?',
        'pm-say-yes-status': 'भेजने के लिए yes / हां / हो बोलें, या रद्द करने के लिए नहीं बोलें।',
        'pm-listening-prefix': 'सुन रहा हूँ...',
        'pm-no-confirmation': 'कोई पुष्टि प्राप्त नहीं हुई। भुगतान रद्द कर दिया गया।',
        'setting-read-payment-details': 'राशि बोलकर सुनाएं',
        'register-password-hint': 'कम से कम 8 अक्षर। आम पासवर्ड और अपने नाम से बचें।',
        'reset-password-hint': 'कम से कम 8 अक्षर। आम पासवर्ड और अपने नाम से बचें।'
    },
    'mr-IN': {
        'tab-login-btn': 'सुरक्षित लॉगिन',
        'tab-register-btn': 'खाते तयार करा',
        'login-username-label': '<i class="fa-solid fa-user"></i> वापरकर्ता नाव (Username)',
        'login-password-label': '<i class="fa-solid fa-lock"></i> पासवर्ड',
        'login-btn-text': 'खाते ॲक्सेस करा',
        'voice-login-title': 'व्हॉइस पासफ्रेज लॉगिन',
        'voice-login-hint': 'वापरकर्ता नाव टाका आणि पासफ्रेज बोलण्यासाठी माइक दाबा',
        'voice-username-label': '<i class="fa-solid fa-user-tag"></i> वापरकर्ता नाव (पर्यायी)',
        'register-name-label': '<i class="fa-solid fa-signature"></i> पूर्ण नाव',
        'register-username-label': '<i class="fa-solid fa-circle-user"></i> वापरकर्ता नाव निवडा',
        'register-password-label': '<i class="fa-solid fa-key"></i> पासवर्ड निवडा',
        'register-mpin-label': '<i class="fa-solid fa-shield-halved"></i> एमपीआयएन सेट करा (४ अंक)',
        'register-passphrase-label': '<i class="fa-solid fa-microphone-lines"></i> व्हॉइस पासफ्रेज',
        'register-question-label': '<i class="fa-solid fa-circle-question"></i> सुरक्षा प्रश्न',
        'register-answer-label': '<i class="fa-solid fa-pen"></i> सुरक्षा उत्तर',
        'register-btn-text': 'खाते नोंदणी करा',
        'dashboard-balances-title': 'खाते शिल्लक (Balances)',
        'dashboard-savings-label': 'बचत खाते (Savings)',
        'dashboard-checking-label': 'चालू खाते (Current)',
        'dashboard-fd-title': 'अलीकडील मुदत ठेव (FD)',
        'dashboard-fd-principal-label': 'मुद्दल रक्कम',
        'dashboard-fd-tenure-label': 'कालावधी (Tenure)',
        'dashboard-fd-rate-label': 'व्याज दर',
        'dashboard-fd-maturity-label': 'मदत संपण्याची तारीख',
        'dashboard-fd-status-label': 'स्थिती (Status)',
        'dashboard-transfer-title': 'त्वरित पैसे हस्तांतरण',
        'dashboard-transfer-recipient': '<i class="fa-solid fa-user"></i> प्राप्तकर्ता',
        'dashboard-transfer-source': '<i class="fa-solid fa-wallet"></i> माध्यमातून द्या',
        'dashboard-transfer-amount': '<i class="fa-solid fa-indian-rupee-sign"></i> रक्कम (Amount)',
        'dashboard-transfer-mpin': '<i class="fa-solid fa-lock"></i> ४-अंकी एमपीआयएन',
        'dashboard-history-title': 'अलीकडील व्यवहार',
        'dashboard-transfer-btn-text': '<i class="fa-solid fa-paper-plane"></i> पेमेंट पाठवा',
        'mic-hint-ready': 'बैंकिंग कमांड बोलण्यासाठी मायक्रोफोन दाबा',
        'mic-hint-listening': 'ऐकत आहे... आता बोला.',
        'placeholder-login-username': 'वापरकर्ता नाव प्रविष्ट करा (उदा. alice)',
        'placeholder-login-password': 'पासवर्ड प्रविष्ट करा (उदा. password123)',
        'placeholder-voice-login-username': 'वापरकर्ता नाव प्रविष्ट करा (उदा. alice)',
        'placeholder-register-name': 'पूर्ण नाव प्रविष्ट करा',
        'placeholder-register-username': 'एक अद्वितीय वापरकर्ता नाव निवडा',
        'placeholder-register-password': 'पासवर्ड निवडा',
        'placeholder-register-mpin': '4-अंकी पिन प्रविष्ट करा',
        'placeholder-register-passphrase': 'उदा. open sesame',
        'placeholder-register-answer': 'तुमचे उत्तर प्रविष्ट करा',
        'placeholder-reset-username': 'वापरकर्ता नाव प्रविष्ट करा (उदा. alice)',
        'placeholder-reset-answer': 'तुमचे उत्तर प्रविष्ट करा',
        'placeholder-reset-new-password': 'नवीन पासवर्ड प्रविष्ट करा',
        'placeholder-reset-voice-answer': 'तुमचे उत्तर प्रविष्ट करा',
        'placeholder-reset-voice-passphrase': 'पासफ्रेज टाइप करा किंवा बोलण्यासाठी माइक दाबा',
        'option-select-recipient': 'प्राप्तकर्ता निवडा',
        'option-savings': 'बचत खाते (Savings)',
        'option-checking': 'चालू खाते (Current)',
        'option-select-question': 'सुरक्षा प्रश्न निवडा',
        'tab-dashboard': 'डॅशबोर्ड',
        'tab-analytics': 'विश्लेषण आणि अंतर्दृष्टी',
        'filter-duration': 'कालावधी',
        'filter-category': 'वर्ग',
        'filter-type': 'व्यवहार प्रकार',
        'metric-income': 'एकूण उत्पन्न',
        'metric-expense': 'एकूण खर्च',
        'metric-savings': 'निव्वळ बचत',
        'metric-count': 'व्यवहार',
        'chart-spending-trend': 'वेळेनुसार खर्चाचा ट्रेंड',
        'chart-spending-category': 'श्रेणीनुसार खर्च',
        'chart-income-vs-expense': 'उत्पन्न विरुद्ध खर्च तुलना',
        'tab-voice': 'व्हॉइस व्यवहार',
        'tab-knowledge': 'ज्ञान केंद्र',
        'voice-mic-header': 'व्हॉइस नियंत्रण',
        'voice-transactions-title': 'व्हॉइस व्यवहार लेजर',
        'k-card-title1': 'व्यवहार सुरक्षा',
        'k-card-desc1': 'सर्व पेमेंटसाठी तुमच्या युनिक ४-अंकी एमपीआयएनची आवश्यकता असते. तुमचा एमपीआयएन किंवा पासवर्ड कधीही कोणाशीही शेअर करू नका. सुरक्षेचा स्तर जोडण्यासाठी, तुमची युनिक व्हॉइस बायोमेट्रिक प्रिंट नोंदवा।',
        'k-card-title2': 'मर्यादा आणि नियम',
        'k-card-desc2': 'बचत खात्यात दररोज व्हॉइस ट्रान्सफरची मर्यादा ₹५०,००० आहे. लॉक-इन कालावधीनुसार मुदत ठेवीचे व्याजदर ६.५% ते ७.८% पर्यंत असतात।',
        'k-card-title3': 'व्हॉइस कमांड मार्गदर्शक',
        'k-card-desc3': 'निधीवाणी एआय नैसर्गिक बोलल्या जाणाऱ्या कमांड समजण्यासाठी प्रगत लॅन्ग्राफ राउटिंगचा वापर करते. इंग्रजी, हिंदी किंवा मराठीत थेट बोलण्याचा प्रयत्न करा।',
        'k-prompts-title': 'उदाहरण व्हॉइस प्रॉम्प्ट्स',
        'k-prompts-intro': 'व्हॉइस असिस्टंट पॅनेलमध्ये ते वापरून पाहण्यासाठी खालील कोणत्याही उदाहरण कमांडवर क्लिक करा:',
        'k-cat-account': 'खाते आणि शिल्लक',
        'k-cat-transfer': 'पैसे हस्तांतरण',
        'k-cat-fd': 'मुदत ठेवी',
        'k-cat-multilingual': 'बहुभाषिक उदाहरणे',
        'btn-k-prompt-sbal': '"माझ्या बचत खात्यातील शिल्लक तपासा"',
        'btn-k-prompt-ledger': '"माझे अलीकडील व्यवहार दाखवा"',
        'btn-k-prompt-cbal': '"माझ्या चालू खात्यातील शिल्लक तपासा"',
        'btn-k-prompt-send-alice': '"बचत खात्यातून एलिस स्मिथला ₹२०० पाठवा"',
        'btn-k-prompt-send-bob': '"चालू खात्यातून बॉब जोन्सला ₹१५०० ट्रान्सफर करा"',
        'btn-k-prompt-fd-details': '"माझे फिक्स डिपॉझिट तपशील दाखवा"',
        'btn-k-prompt-fd-rates': '"नवीनतम एफडी व्याज दर काय आहे?"',
        'k-support-title': 'सहायता डेस्क',
        'k-support-intro': 'व्याजदर, बँकिंग धोरणे किंवा शाखेच्या वेळेबद्दल काही प्रश्न आहेत? खालील आमच्या मदत तज्ञाला विचारा:',
        'k-query-label': '<i class="fa-solid fa-pen"></i> तुमचा प्रश्न टाइप करा',
        'btn-k-submit': '<i class="fa-solid fa-paper-plane"></i> चौकशी सबमिट करा',
        'lbl-k-response-title': 'मदत तज्ञाचा प्रतिसाद:',
        'placeholder-k-query-input': 'उदा. शाखेची वेळ काय आहे? तुम्ही कर्ज देता का?',
        'th-date': 'तारीख',
        'th-desc': 'तपशील',
        'th-cat': 'वर्ग',
        'th-type': 'प्रकार',
        'th-amount': 'रक्कम',
        'payment-modal-title': 'पेमेंट मंजूर करा',
        'payment-approve-btn': '<i class="fa-solid fa-check"></i> मंजूर करा',
        'payment-try-again-btn': '<i class="fa-solid fa-rotate-right"></i> पुन्हा प्रयत्न करा',
        'payment-use-mpin-btn': 'त्याऐवजी MPIN वापरा',
        'payment-cancel-btn': 'रद्द करा',
        'pm-summary': 'Rs {amount} -> {recipient}',
        'pm-starting-camera': 'कॅमेरा सुरू होत आहे...',
        'pm-hold-still': 'चेहऱ्याची पडताळणी सुरू आहे... कृपया स्थिर राहा.',
        'pm-enter-mpin-first': 'तुमचा MPIN टाका, आणि नंतर कॅमेऱ्याकडे पहा',
        'pm-invalid-mpin': 'कृपया वैध 4-अंकी MPIN टाका.',
        'pm-camera-unavailable': 'कॅमेरा उपलब्ध नाही. कृपया त्याऐवजी तुमचा MPIN वापरा.',
        'pm-service-unavailable': 'चेहरा पडताळणी सध्या उपलब्ध नाही. कृपया तुमचा MPIN वापरा.',
        'pm-expired': 'ही हस्तांतरण विनंती कालबाह्य झाली आहे. कृपया पुन्हा विचारा.',
        'pm-submitting': 'मंजुरीची पडताळणी होत आहे...',
        'pm-dark': 'खूप अंधार आहे. कृपया दिवा लावा आणि समोर पहा.',
        'pm-mpin-fallback-notice': 'हे हस्तांतरण पूर्ण करण्यासाठी कृपया तुमचा 4-अंकी MPIN टाका.',
        'pm-reason-over-per-tx': 'Rs {face_only_max} पेक्षा जास्त रकमेच्या पेमेंटसाठी MPIN आवश्यक आहे.',
        'pm-reason-over-rolling-cap': 'MPIN आवश्यक आहे: तुम्ही गेल्या 24 तासांत तुमच्या Rs {face_only_cap} च्या फेस-ओनली मर्यादेपैकी Rs {rolling_total} वापरले आहेत.',
        'pm-countdown': '{recipient} यांना Rs {amount} मंजूर होत आहेत ({seconds})...',
        'pm-done-summary': 'पूर्ण झाले. {recipient} यांना Rs {amount} पाठवले.',
        'pm-screen-sent': '{recipient} यांना Rs {amount} पाठवले.',
        'pm-cancelled-retry': 'रद्द केले.',
        'pm-cue-open-private': 'कृपया स्क्रीन पहा.',
        'pm-cue-done-private': 'पेमेंट पूर्ण झाले.',
        'pm-cue-cancelled-private': 'रद्द केले.',
        'pm-cue-open-aloud': '{recipient} यांना Rs {amount} पाठवू का?',
        'pm-say-yes-status': 'पाठवण्यासाठी yes / हां / हो बोला, किंवा रद्द करण्यासाठी नाही बोला.',
        'pm-listening-prefix': 'ऐकत आहे...',
        'pm-no-confirmation': 'कोणतीही पुष्टी मिळाली नाही. पेमेंट रद्द केले.',
        'setting-read-payment-details': 'रक्कम बोलून दाखवा',
        'register-password-hint': 'किमान 8 अक्षरे. सामान्य पासवर्ड आणि तुमचे नाव टाळा.',
        'reset-password-hint': 'किमान 8 अक्षरे. सामान्य पासवर्ड आणि तुमचे नाव टाळा.'
    }
};

function getPaymentText(key, vars = {}) {
    const langData = translations[selectedLanguage] || translations['en-IN'];
    let template = langData[key] || translations['en-IN'][key] || '';
    for (const [k, v] of Object.entries(vars)) {
        template = template.replace(new RegExp(`\\{${k}\\}`, 'g'), String(v));
    }
    return template;
}

function appendAssistantChatMessage(text, activeAgent = null) {
    if (!chatDisplay) return;
    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    const assistantBubble = document.createElement('div');
    assistantBubble.className = 'chat-bubble assistant-bubble';

    const assistantTag = document.createElement('span');
    assistantTag.className = 'bubble-tag';
    assistantTag.textContent = activeAgent ? `NidhiVani [${activeAgent}]:` : 'NidhiVani Assistant:';

    const assistantText = document.createElement('p');
    assistantText.innerHTML = formatAssistantResponse(text);

    const assistantMeta = document.createElement('div');
    assistantMeta.className = 'whatsapp-meta-row';
    assistantMeta.innerHTML = `<span>${timeStr}</span>`;

    assistantBubble.appendChild(assistantTag);
    assistantBubble.appendChild(assistantText);
    assistantBubble.appendChild(assistantMeta);
    chatDisplay.appendChild(assistantBubble);
    chatDisplay.scrollTop = chatDisplay.scrollHeight;
}

function extractPendingTransferSummary(responseText) {
    if (!responseText || typeof responseText !== 'string') return null;
    if (/incorrect mpin|गलत एमपीआईएन|चुकीचा एमपीआयएन/i.test(responseText)) {
        return null;
    }
    let m = responseText.match(/Sending\s+Rs\s*([\d,]+(?:\.\d+)?)\s+to\s+([^.]+)\./i);
    if (m) {
        return { amount: parseFloat(m[1].replace(/,/g, '')), recipientName: m[2].trim() };
    }
    m = responseText.match(/₹\s*([\d,]+(?:\.\d+)?)\s+to\s+([^.]+)\./);
    if (m) {
        return { amount: parseFloat(m[1].replace(/,/g, '')), recipientName: m[2].trim() };
    }
    m = responseText.match(/(.+?)\s+को\s+Rs\s*([\d,]+(?:\.\d+)?)\s+भेज\s+रहे/i);
    if (m) {
        return { amount: parseFloat(m[2].replace(/,/g, '')), recipientName: m[1].trim() };
    }
    m = responseText.match(/आपका\s+(.+?)\s+को\s+₹\s*([\d,]+(?:\.\d+)?)\s+का/);
    if (m) {
        return { amount: parseFloat(m[2].replace(/,/g, '')), recipientName: m[1].trim() };
    }
    m = responseText.match(/(.+?)\s+यांना\s+Rs\s*([\d,]+(?:\.\d+)?)\s+पाठवत/i);
    if (m) {
        return { amount: parseFloat(m[2].replace(/,/g, '')), recipientName: m[1].trim() };
    }
    m = responseText.match(/आपले\s+(.+?)\s+ला\s+₹\s*([\d,]+(?:\.\d+)?)\s+चे/);
    if (m) {
        return { amount: parseFloat(m[2].replace(/,/g, '')), recipientName: m[1].trim() };
    }
    return null;
}

function translateUI() {
    const lang = selectedLanguage;
    const langData = translations[lang] || translations['en-IN'];

    for (const selector in elementSelectors) {
        const key = elementSelectors[selector];
        const el = document.querySelector(selector);
        if (el && langData[key]) {
            el.innerHTML = langData[key];
        }
    }

    for (const selector in placeholderSelectors) {
        const key = placeholderSelectors[selector];
        const el = document.querySelector(selector);
        if (el && langData[key]) {
            el.placeholder = langData[key];
        }
    }

    if (micHintText) {
        if (isRecording) {
            micHintText.textContent = langData['mic-hint-listening'];
        } else {
            micHintText.textContent = langData['mic-hint-ready'];
        }
    }
}

// Audio Recording State
let mediaRecorder = null;
let audioChunks = [];
let voiceAudioBase64 = null;
let voiceAudioMime = null;
let enrolledVoiceAudioBase64 = null;
let enrolledVoiceAudioMime = null;
let resetVoiceAudioBase64 = null;
let resetVoiceAudioMime = null;

async function startAudioRecording() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        let mimeType = 'audio/webm';
        if (MediaRecorder.isTypeSupported('audio/webm;codecs=opus')) {
            mimeType = 'audio/webm;codecs=opus';
        } else if (MediaRecorder.isTypeSupported('audio/webm')) {
            mimeType = 'audio/webm';
        } else if (MediaRecorder.isTypeSupported('audio/ogg;codecs=opus')) {
            mimeType = 'audio/ogg;codecs=opus';
        } else if (MediaRecorder.isTypeSupported('audio/mp4')) {
            mimeType = 'audio/mp4';
        }

        voiceAudioMime = mimeType;
        audioChunks = [];
        mediaRecorder = new MediaRecorder(stream, { mimeType });

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.start();
        console.log("MediaRecorder started with MIME:", mimeType);
    } catch (err) {
        console.error("Error starting audio recording:", err);
    }
}

function stopAudioRecording() {
    return new Promise((resolve) => {
        if (!mediaRecorder || mediaRecorder.state === 'inactive') {
            resolve(null);
            return;
        }

        mediaRecorder.onstop = async () => {
            const audioBlob = new Blob(audioChunks, { type: voiceAudioMime });
            if (mediaRecorder.stream) {
                mediaRecorder.stream.getTracks().forEach(track => track.stop());
            }

            const reader = new FileReader();
            reader.readAsDataURL(audioBlob);
            reader.onloadend = () => {
                const base64Data = reader.result.split(',')[1];
                resolve(base64Data);
            };
        };

        mediaRecorder.stop();
    });
}

// Speech Recognition & Synthesis Initialization
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.lang = selectedLanguage;
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;

    recognition.onstart = () => {
        if (activeSpeechMode === 'assistant') {
            isRecording = true;
            micContainer.classList.add('recording');
            micIcon.className = 'fa-solid fa-square';
            micHintText.textContent = "Listening... Speak now.";
            const activeIndicator = document.querySelector('.voice-active-indicator');
            if (activeIndicator) activeIndicator.classList.add('listening');
        }
    };

    recognition.onerror = (event) => {
        if (paymentModalState || activeSpeechMode === 'payment_cancel') {
            debugSpeechLog('modal recognition error', event.error);
            if (paymentModalState && !paymentModalInFlight) {
                scheduleModalRecognitionRestart(250);
            }
            return;
        }
        console.error('Speech recognition error:', event.error);
        stopSpeechEngine();
        if (activeSpeechMode === 'assistant') {
            micHintText.textContent = `Error: ${event.error}. Try again.`;
        } else if (activeSpeechMode === 'login') {
            voiceLoginStatus.className = 'voice-login-status error';
            voiceLoginStatus.textContent = `Error: ${event.error}`;
        } else if (activeSpeechMode === 'voice2fa') {
            voice2FAStatus.className = 'voice-2fa-status error';
            voice2FAStatus.textContent = `Error: ${event.error}`;
        } else if (activeSpeechMode === 'dictate_reset_voice') {
            const badge = document.getElementById('reset-voice-enrollment-badge');
            if (badge) {
                badge.className = 'voice-enrollment-badge error';
                badge.textContent = `Error: ${event.error}`;
            }
        } else if (activeSpeechMode === 'face_username') {
            faceLoginStatus.className = 'face-login-status error';
            faceLoginStatus.textContent = `Error: ${event.error}`;
        }
    };

    recognition.onend = () => {
        if (paymentModalState || activeSpeechMode === 'payment_cancel') {
            debugSpeechLog('modal recognition ended');
            if (paymentModalState && !paymentModalInFlight) {
                scheduleModalRecognitionRestart(150);
            }
            return;
        }
        stopSpeechEngine();
    };

    recognition.onresult = async (event) => {
        if (paymentModalState || activeSpeechMode === 'payment_cancel') {
            for (let rIdx = event.resultIndex; rIdx < event.results.length; rIdx++) {
                const res = event.results[rIdx];
                const alts = [];
                const altCount = Math.min(res.length, 3);
                for (let aIdx = 0; aIdx < altCount; aIdx++) {
                    if (res[aIdx] && res[aIdx].transcript) {
                        alts.push(res[aIdx].transcript);
                    }
                }
                debugSpeechLog('modal recognition result', {
                    isFinal: res.isFinal,
                    armed: paymentModalConfirmArmed,
                    speaking: ('speechSynthesis' in window && window.speechSynthesis.speaking),
                    alts
                });
                if (!paymentModalState || paymentModalInFlight) return;
                if (alts.some(alt => !matchesAppSpokenText(alt) && isModalStopTranscript(alt, paymentModalState.amount))) {
                    handlePaymentModalCancel({ spokenStop: true });
                    return;
                }
                const ttsSpeaking = ('speechSynthesis' in window && window.speechSynthesis.speaking);
                if (
                    res.isFinal &&
                    paymentModalState.required === 'face' &&
                    paymentModalConfirmArmed &&
                    !ttsSpeaking &&
                    !paymentModalConfirmed &&
                    alts.some(alt => isModalConfirmTranscript(alt))
                ) {
                    confirmAndCaptureChatPayment();
                    return;
                }
            }
            return;
        }
        const transcript = event.results[0][0].transcript;
        if (activeSpeechMode === 'assistant') {
            handleUserSpeech(transcript);
        } else if (activeSpeechMode === 'login') {
            voiceLoginStatus.textContent = "Processing voice print...";
            const base64Audio = await stopAudioRecording();
            handleVoiceLogin(transcript, base64Audio);
        } else if (activeSpeechMode === 'dictate') {
            const base64Audio = await stopAudioRecording();
            handleDictatePassphrase(transcript, base64Audio);
        } else if (activeSpeechMode === 'voice2fa') {
            voice2FAStatus.textContent = "Processing voice print...";
            const base64Audio = await stopAudioRecording();
            handleVoice2FA(transcript, base64Audio);
        } else if (activeSpeechMode === 'dictate_reset_voice') {
            const base64Audio = await stopAudioRecording();
            handleResetVoiceDictate(transcript, base64Audio);
        } else if (activeSpeechMode === 'face_username') {
            handleFaceUsernameSpeech(transcript);
        }
    };
} else {
    micHintText.textContent = "Speech recognition not supported in this browser. Use Chrome/Edge.";
    micBtn.disabled = true;
    micBtn.style.opacity = '0.5';
    voiceLoginBtn.disabled = true;
    voiceLoginBtn.style.opacity = '0.5';
    dictatePassphraseBtn.disabled = true;
    dictatePassphraseBtn.style.opacity = '0.5';
    if (faceUsernameMicBtn) {
        faceUsernameMicBtn.disabled = true;
        faceUsernameMicBtn.style.opacity = '0.5';
    }
    const dictateResetVoiceBtn = document.getElementById('dictate-reset-voice-btn');
    if (dictateResetVoiceBtn) {
        dictateResetVoiceBtn.disabled = true;
        dictateResetVoiceBtn.style.opacity = '0.5';
    }
}

function stopSpeechEngine() {
    isRecording = false;
    micContainer.classList.remove('recording');
    micIcon.className = 'fa-solid fa-microphone';
    micHintText.textContent = "Tap the microphone to speak a banking command";
    const activeIndicator = document.querySelector('.voice-active-indicator');
    if (activeIndicator) activeIndicator.classList.remove('listening');

    isVoiceLoginRecording = false;
    voiceLoginMicWrapper.classList.remove('listening');
    if (activeSpeechMode === 'login' && voiceLoginStatus.textContent === "Listening to passphrase...") {
        voiceLoginStatus.textContent = "Tap mic to retry";
    }

    isDictateRecording = false;
    dictatePassphraseBtn.classList.remove('listening');

    isResetVoiceRecording = false;
    const dictateResetVoiceBtn = document.getElementById('dictate-reset-voice-btn');
    if (dictateResetVoiceBtn) {
        dictateResetVoiceBtn.classList.remove('listening');
    }

    isVoice2FARecording = false;
    if (typeof voice2FAMicBtn !== 'undefined' && voice2FAMicBtn) {
        voice2FAMicBtn.parentElement.classList.remove('listening');
        const icon = document.getElementById('voice-2fa-mic-icon');
        if (icon) icon.className = 'fa-solid fa-microphone';
    }
    if (activeSpeechMode === 'voice2fa' && typeof voice2FAStatus !== 'undefined' && voice2FAStatus.textContent === "Listening to passphrase...") {
        voice2FAStatus.textContent = "Tap mic to retry";
    }

    isFaceUsernameRecording = false;
    if (faceUsernameMicBtn) {
        faceUsernameMicBtn.classList.remove('listening');
    }
    if (activeSpeechMode === 'face_username') {
        if (typeof recognition !== 'undefined' && recognition) {
            recognition.lang = selectedLanguage;
        }
        if (faceLoginStatus && faceLoginStatus.textContent === "Listening for username...") {
            faceLoginStatus.textContent = "Tap mic to say your username or type it below";
        }
    }

    // Stop MediaRecorder if running and discard
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        try {
            mediaRecorder.stop();
            if (mediaRecorder.stream) {
                mediaRecorder.stream.getTracks().forEach(track => track.stop());
            }
        } catch (e) {
            console.error("Error stopping mediaRecorder during shutdown:", e);
        }
    }
}

// Speak response out loud using browser TTS
function speakText(text, onFinished = null) {
    if (!('speechSynthesis' in window)) {
        if (typeof onFinished === 'function') onFinished();
        return;
    }

    let textToSpeak = text;
    // If the response contains a table, filter out the rows so they are not spoken out
    if (text && text.includes('|')) {
        const lines = text.split('\n');
        const nonTableLines = lines.filter(line => !line.trim().startsWith('|'));
        textToSpeak = nonTableLines.join(' ').trim();
        if (!textToSpeak) {
            textToSpeak = "Here is your transaction history.";
        }
    }

    const cleanText = (textToSpeak || '').replace(/\[Simulation Mode\]/g, '').replace(/\[Simulation\]/g, '').trim();
    if (!cleanText) {
        if (typeof onFinished === 'function') onFinished();
        return;
    }

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    const voices = window.speechSynthesis.getVoices();
    let targetVoice = null;
    let voiceLang = selectedLanguage;

    // Auto-detect Devanagari script for speech synthesis
    if (/[\u0900-\u097F]/.test(cleanText)) {
        const mrMarkers = ['आहे', 'नाही', 'पत्ता', 'शाखा', 'सांगा', 'शिल्लक', 'वेळ', 'काय', 'मुदत', 'ठेव', 'कर्ज', 'दर', 'शून्य', 'पुणे', 'मुंबई', 'यांना', 'पाठवत'];
        if (mrMarkers.some(m => cleanText.includes(m)) || selectedLanguage === 'mr-IN') {
            voiceLang = 'mr-IN';
        } else {
            voiceLang = 'hi-IN';
        }
    }

    utterance.lang = voiceLang;

    if (voiceLang === 'hi-IN') {
        targetVoice = voices.find(voice =>
            voice.lang.includes('hi') || voice.name.includes('हिन्दी') || voice.name.includes('Hindi')
        );
    } else if (voiceLang === 'mr-IN') {
        targetVoice = voices.find(voice =>
            voice.lang.includes('mr') || voice.name.includes('मराठी') || voice.name.includes('Marathi')
        );
        if (!targetVoice) {
            targetVoice = voices.find(voice =>
                voice.lang.includes('hi') || voice.name.includes('हिन्दी') || voice.name.includes('Hindi')
            );
        }
    } else {
        targetVoice = voices.find(voice =>
            voice.lang.includes('en') && (voice.name.includes('Google') || voice.name.includes('Natural') || voice.name.includes('Samantha') || voice.name.includes('India'))
        );
    }
    if (targetVoice) utterance.voice = targetVoice;

    let done = false;
    currentSpokenCueNormalized = cleanText.toLowerCase().trim();
    const finishOnce = () => {
        if (done) return;
        done = true;
        clearTimeout(fallbackTimer);
        if (typeof onFinished === 'function') onFinished();
    };
    const fallbackMs = Math.min(8000, Math.max(1500, cleanText.length * 85));
    const fallbackTimer = setTimeout(finishOnce, fallbackMs);
    utterance.onend = finishOnce;
    utterance.onerror = finishOnce;

    window.speechSynthesis.speak(utterance);
}

// Fetch voices early
if (window.speechSynthesis) {
    window.speechSynthesis.getVoices();
}

// Traditional UI triggers: Tabs navigation
tabLoginBtn.addEventListener('click', () => {
    tabLoginBtn.classList.add('active');
    tabRegisterBtn.classList.remove('active');
    loginFormPanel.classList.remove('hidden');
    registerFormPanel.classList.add('hidden');
});

tabRegisterBtn.addEventListener('click', () => {
    tabRegisterBtn.classList.add('active');
    tabLoginBtn.classList.remove('active');
    registerFormPanel.classList.remove('hidden');
    loginFormPanel.classList.add('hidden');
});

// Credentials Login Form Submission
loginForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const username = document.getElementById('login-username').value;
    const password = document.getElementById('login-password').value;

    try {
        const response = await fetch('/api/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username, password })
        });

        if (!response.ok) {
            const err = await response.json();
            alert(err.detail || "Invalid login credentials.");
            return;
        }

        const data = await response.json();
        if (data.success) {
            if (data.token) {
                sessionStorage.setItem('accessToken', data.token);
            }
            loginUser(data.username, data.name);
        }
    } catch (err) {
        console.error(err);
        alert("Server communication error.");
    }
});

// Show/hide password toggle buttons
document.querySelectorAll('[data-password-toggle]').forEach((toggleBtn) => {
    toggleBtn.addEventListener('click', () => {
        const targetId = toggleBtn.getAttribute('data-password-toggle');
        const inputEl = targetId ? document.getElementById(targetId) : null;
        if (!inputEl) return;
        const willShow = inputEl.type === 'password';
        inputEl.type = willShow ? 'text' : 'password';
        toggleBtn.setAttribute('aria-label', willShow ? 'Hide password' : 'Show password');
        toggleBtn.setAttribute('title', willShow ? 'Hide password' : 'Show password');
        const icon = toggleBtn.querySelector('i');
        if (icon) {
            icon.classList.toggle('fa-eye', !willShow);
            icon.classList.toggle('fa-eye-slash', willShow);
        }
    });
});

// Registration Form Submission
registerForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const submitBtn = registerForm.querySelector('button[type="submit"]');
    if (submitBtn && submitBtn.disabled) return;

    const registerErrorEl = document.getElementById('register-error-msg');
    if (registerErrorEl) {
        registerErrorEl.textContent = '';
        registerErrorEl.classList.add('hidden');
    }

    const name = document.getElementById('register-name').value;
    const username = document.getElementById('register-username').value;
    const password = document.getElementById('register-password').value;
    const mpin = document.getElementById('register-mpin').value;
    const voicePassphrase = document.getElementById('register-passphrase').value;
    const securityQuestion = document.getElementById('register-question').value;
    const securityAnswer = document.getElementById('register-answer').value;

    const originalSubmitHTML = submitBtn ? submitBtn.innerHTML : '';
    if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.textContent = 'Creating your account...';
    }

    // Enrolling voice audio print is now optional, so we bypass this validation.

    try {
        const response = await fetch('/api/register', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name,
                username,
                password,
                mpin,
                voice_passphrase: voicePassphrase,
                voice_audio_base64: enrolledVoiceAudioBase64,
                voice_audio_mime: enrolledVoiceAudioMime,
                security_question: securityQuestion,
                security_answer: securityAnswer,
                face_image_base64: capturedFaceBase64,
                language: selectedLanguage
            })
        });

        if (!response.ok) {
            const err = await response.json();
            const msg = err.detail || "Registration failed.";
            if (registerErrorEl) {
                registerErrorEl.textContent = msg;
                registerErrorEl.classList.remove('hidden');
            }
            alert(msg);
            return;
        }

        const data = await response.json();
        if (data.success) {
            if (data.token) {
                sessionStorage.setItem('accessToken', data.token);
            }
            alert("Account registered successfully!");
            enrolledVoiceAudioBase64 = null;
            enrolledVoiceAudioMime = null;
            capturedFaceBase64 = null;
            const badge = document.getElementById('voice-enrollment-badge');
            if (badge) {
                badge.className = 'voice-enrollment-badge';
                badge.textContent = '';
            }
            const faceBadge = document.getElementById('face-register-status');
            if (faceBadge) {
                faceBadge.className = 'face-enrollment-badge';
                faceBadge.textContent = 'No face scanned yet';
            }

            loginUser(data.username, data.name);
        }
    } catch (err) {
        console.error(err);
        alert("Registration server error.");
    } finally {
        if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.innerHTML = originalSubmitHTML;
        }
    }
});
logoutBtn.addEventListener('click', () => {
    logoutUser();
});

function getRememberedUser() {
    try {
        const raw = localStorage.getItem('rememberedUser');
        if (!raw) return null;
        const parsed = JSON.parse(raw);
        if (parsed && typeof parsed.username === 'string' && parsed.username.trim()) {
            return { username: parsed.username.trim(), name: (parsed.name || parsed.username).trim() };
        }
    } catch (e) {
        console.warn('Invalid rememberedUser in localStorage:', e);
    }
    return null;
}

function setRememberedUser(username, name) {
    localStorage.setItem('rememberedUser', JSON.stringify({ username, name }));
}

function clearRememberedUser() {
    localStorage.removeItem('rememberedUser');
}

function syncRememberedUserUI() {
    const remembered = getRememberedUser();
    const voiceUserInput = document.getElementById('voice-login-username');
    if (remembered) {
        if (rememberedUserLabel) {
            rememberedUserLabel.textContent = `Continue as ${remembered.name}`;
        }
        if (rememberedUserBanner) rememberedUserBanner.classList.remove('hidden');
        if (faceLoginUsernameGroup) faceLoginUsernameGroup.classList.add('hidden');
        if (faceUsernameConfirm) faceUsernameConfirm.classList.add('hidden');
        pendingSpokenUsernameConfirm = false;
        if (voiceUserInput && !voiceUserInput.value.trim()) {
            voiceUserInput.value = remembered.username;
        }
    } else {
        if (rememberedUserBanner) rememberedUserBanner.classList.add('hidden');
        if (faceLoginUsernameGroup) faceLoginUsernameGroup.classList.remove('hidden');
    }
}

function normalizeSpokenUsername(rawText) {
    const wordMap = {
        zero: '0', oh: '0',
        one: '1', two: '2', three: '3', four: '4',
        five: '5', six: '6', seven: '7', eight: '8', nine: '9'
    };
    const lower = String(rawText || '').toLowerCase();
    const tokens = lower.replace(/[.,!?]/g, ' ').split(/\s+/).filter(Boolean);
    const out = [];
    for (let i = 0; i < tokens.length; i++) {
        const tok = tokens[i];
        if (tok === 'double' && i + 1 < tokens.length) {
            const nextTok = tokens[i + 1];
            const nextDigit = wordMap[nextTok] !== undefined ? wordMap[nextTok] : (/^\d$/.test(nextTok) ? nextTok : null);
            if (nextDigit !== null) {
                out.push(nextDigit + nextDigit);
                i++;
                continue;
            }
        }
        out.push(wordMap[tok] !== undefined ? wordMap[tok] : tok);
    }
    return out.join('').replace(/[\s.,!?]/g, '');
}

function getTargetFaceUsername() {
    const remembered = getRememberedUser();
    if (remembered && remembered.username) {
        return remembered.username;
    }
    return faceLoginUsername ? faceLoginUsername.value.trim().toLowerCase() : '';
}

function handleFaceUsernameSpeech(transcript) {
    if (typeof recognition !== 'undefined' && recognition) {
        recognition.lang = selectedLanguage;
    }
    const normalized = normalizeSpokenUsername(transcript);
    if (!normalized) {
        pendingSpokenUsernameConfirm = false;
        if (faceUsernameConfirm) faceUsernameConfirm.classList.add('hidden');
        faceLoginStatus.className = 'face-login-status error';
        faceLoginStatus.textContent = 'Could not hear a valid username. Please try again or type it.';
        return;
    }
    if (faceLoginUsername) {
        faceLoginUsername.value = normalized;
    }
    pendingSpokenUsernameConfirm = true;
    if (faceUsernameConfirmText) {
        faceUsernameConfirmText.textContent = `Continue as ${normalized}?`;
    }
    if (faceUsernameConfirm) {
        faceUsernameConfirm.classList.remove('hidden');
    }
    faceLoginStatus.className = 'face-login-status';
    faceLoginStatus.textContent = `Heard "${normalized}". Tap Yes to continue or Not you? to retry.`;
}

// Trigger login context UI
function loginUser(username, name, isFreshLogin = true) {
    currentUser = { username, name };
    sessionStorage.setItem('currentUser', JSON.stringify(currentUser));
    setRememberedUser(username, name);

    // Toggle container views
    authContainer.classList.add('hidden');
    dashboardContainer.classList.remove('hidden');
    userProfile.classList.remove('hidden');
    loggedUserName.textContent = name;

    // Switch to Summary Tab as default after login
    if (typeof switchDashboardTab === 'function') {
        switchDashboardTab('tab-summary-btn');
    }

    // Load initial user state
    fetchInitialState(username);

    // Populate Quick Transfer recipients
    populatePaymentRecipients(username);

    // Speak welcome message only after a fresh login, never on session restore/page refresh
    if (isFreshLogin) {
        speakText(`Welcome to NidhiVani AI, ${name}! How can I help you today?`);
    }
}

let isLoggingOut = false;

async function logoutUser() {
    if (isLoggingOut) return;
    isLoggingOut = true;
    window.speechSynthesis.cancel();
    if (sessionStorage.getItem('accessToken')) {
        try {
            await fetchWithAuth('/api/logout', { method: 'POST' });
        } catch (_) {}
    }
    sessionStorage.removeItem('currentUser');
    sessionStorage.removeItem('accessToken');
    currentUser = null;
    window.location.reload();
}

// Speech Actions orchestration

// 1. Voice login mic trigger
voiceLoginBtn.addEventListener('click', async () => {
    if (!recognition) return;
    if (isVoiceLoginRecording) {
        recognition.stop();
    } else {
        window.speechSynthesis.cancel();
        activeSpeechMode = 'login';
        isVoiceLoginRecording = true;
        voiceLoginMicWrapper.classList.add('listening');
        voiceLoginStatus.className = 'voice-login-status';
        voiceLoginStatus.textContent = "Listening to passphrase...";

        await startAudioRecording();
        recognition.lang = selectedLanguage;
        recognition.start();
    }
});

// Handle matched voice login transcription
async function handleVoiceLogin(text, base64Audio) {
    if (!text || text.trim() === '') {
        voiceLoginStatus.textContent = "No voice heard. Try again.";
        return;
    }
    voiceLoginStatus.className = 'voice-login-status processing';
    voiceLoginStatus.textContent = `Verifying passphrase...`;

    const voiceUsername = document.getElementById('voice-login-username').value.trim();
    if (!voiceUsername) {
        voiceLoginStatus.className = 'voice-login-status error';
        voiceLoginStatus.textContent = "Please enter your username first.";
        return;
    }

    try {
        const response = await fetch('/api/voice-login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                username: voiceUsername || null,
                passphrase: text,
                voice_audio_base64: base64Audio,
                voice_audio_mime: voiceAudioMime
            })
        });

        const data = await response.json();
        if (data.success) {
            voiceLoginStatus.className = 'voice-login-status success';
            voiceLoginStatus.textContent = data.message || "Welcome back!";
            speakText(`Voice verification successful. Welcome back, ${data.name}!`);
            if (data.token) {
                sessionStorage.setItem('accessToken', data.token);
            }
            setTimeout(() => {
                loginUser(data.username, data.name);
            }, 1500);
        } else {
            voiceLoginStatus.className = 'voice-login-status error';
            voiceLoginStatus.textContent = data.message || "Voice print not matched.";
            speakText(data.message || "Access denied. Voice print not recognized.");
        }
    } catch (err) {
        console.error(err);
        voiceLoginStatus.className = 'voice-login-status error';
        voiceLoginStatus.textContent = "Auth server offline.";
        speakText("Biometric verification server offline.");
    }
}

// 2. Dictate voice passphrase in Registration
dictatePassphraseBtn.addEventListener('click', async () => {
    if (!recognition) return;
    if (isDictateRecording) {
        recognition.stop();
    } else {
        window.speechSynthesis.cancel();
        activeSpeechMode = 'dictate';
        isDictateRecording = true;
        dictatePassphraseBtn.classList.add('listening');

        await startAudioRecording();
        recognition.lang = selectedLanguage;
        recognition.start();
    }
});

function handleDictatePassphrase(text, base64Audio) {
    if (!text || text.trim() === '') return;
    const phrase = text.replace(/[.!?]/g, '').trim().toLowerCase();
    document.getElementById('register-passphrase').value = phrase;

    enrolledVoiceAudioBase64 = base64Audio;
    enrolledVoiceAudioMime = voiceAudioMime;

    const badge = document.getElementById('voice-enrollment-badge');
    if (badge) {
        badge.className = 'voice-enrollment-badge success';
        badge.innerHTML = '<i class="fa-solid fa-circle-check"></i> Voice print captured successfully!';
    }

    speakText(`Recorded passphrase and captured voice print successfully.`);
}

// 3. Main Voice assistant trigger
micBtn.addEventListener('click', () => {
    if (!recognition) return;

    if (isRecording) {
        recognition.stop();
    } else {
        window.speechSynthesis.cancel();
        activeSpeechMode = 'assistant';
        try {
            recognition.lang = selectedLanguage;
            recognition.start();
        } catch (e) {
            console.error(e);
        }
    }
});

// Bind tags suggestion click behaviors
document.querySelectorAll('.suggest-tag').forEach(tag => {
    tag.addEventListener('click', () => {
        const text = tag.textContent.replace(/"/g, '');
        handleUserSpeech(text);
    });
});

// MPIN typing entry confirm & cancel buttons click actions
mpinSubmitBtn.addEventListener('click', () => {
    const pin = typeMpinInput.value.trim();
    if (pin.length === 4) {
        handleUserSpeech(pin);
        typeMpinInput.value = '';
    } else {
        alert("Please enter a valid 4-digit MPIN.");
    }
});

mpinCancelBtn.addEventListener('click', () => {
    handleUserSpeech("cancel");
    typeMpinInput.value = '';
});

typeMpinInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        mpinSubmitBtn.click();
    }
});

// PDF Statement Modal triggers and form handling
if (statementModalBtn) {
    statementModalBtn.addEventListener('click', () => {
        statementModal.classList.remove('hidden');
        statementForm.reset();
        dateRangeInputs.classList.add('hidden');
        statementStartDate.value = '';
        statementEndDate.value = '';
    });
}

const hideStatementModal = () => {
    statementModal.classList.add('hidden');
};

if (closeStatementModalBtn) closeStatementModalBtn.addEventListener('click', hideStatementModal);
if (cancelStatementBtn) cancelStatementBtn.addEventListener('click', hideStatementModal);

statementModal.addEventListener('click', (e) => {
    if (e.target === statementModal) {
        hideStatementModal();
    }
});

document.querySelectorAll('input[name="statement-scope"]').forEach(radio => {
    radio.addEventListener('change', (e) => {
        if (e.target.value === 'datewise') {
            dateRangeInputs.classList.remove('hidden');
        } else {
            dateRangeInputs.classList.add('hidden');
        }
    });
});

statementForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (!currentUser) return;

    const scope = document.querySelector('input[name="statement-scope"]:checked').value;
    let limit = null;
    let startDate = null;
    let endDate = null;

    if (scope === 'datewise') {
        startDate = statementStartDate.value;
        endDate = statementEndDate.value;
        if (!startDate || !endDate) {
            alert("Please select both start and end dates.");
            return;
        }
    } else {
        limit = parseInt(scope);
    }

    const generateBtn = document.getElementById('generate-pdf-btn');
    const originalHtml = generateBtn.innerHTML;
    generateBtn.disabled = true;
    generateBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Processing...';

    try {
        let url = `/api/transactions?username=${encodeURIComponent(currentUser.username)}`;
        if (limit) url += `&limit=${limit}`;
        if (startDate) url += `&start_date=${startDate}`;
        if (endDate) url += `&end_date=${endDate}`;

        const response = await fetchWithAuth(url);
        if (!response.ok) {
            throw new Error(`Failed to fetch transactions`);
        }

        const transactions = await response.json();
        if (transactions.length === 0) {
            alert("No transactions found matching the selected filters.");
        } else {
            await generatePDFStatement(transactions, scope, startDate, endDate);
        }
        hideStatementModal();
    } catch (err) {
        console.error(err);
        alert("Error generating PDF statement. Please try again.");
    } finally {
        generateBtn.disabled = false;
        generateBtn.innerHTML = originalHtml;
    }
});

// Generate and save banking transaction statement PDF
async function generatePDFStatement(transactions, scope, startDate, endDate) {
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF();

    const primaryColor = [20, 28, 47]; // #141c2f (Dark Navy)

    // Add Header Bar
    doc.setFillColor(...primaryColor);
    doc.rect(0, 0, 210, 40, 'F');

    // Branding Title
    doc.setFont("Helvetica", "bold");
    doc.setFontSize(22);
    doc.setTextColor(255, 255, 255);
    doc.text("NIDHIVANI AI", 15, 24);

    // Subtitle
    doc.setFont("Helvetica", "normal");
    doc.setFontSize(9.5);
    doc.setTextColor(144, 160, 199);
    doc.text("Secure Digital Voice Banking Statement", 15, 31);

    // Customer details (Right-aligned in header)
    doc.setFont("Helvetica", "normal");
    doc.setFontSize(9);
    doc.setTextColor(255, 255, 255);
    doc.text(`Account Holder: ${currentUser.name}`, 195, 17, { align: "right" });
    doc.text(`Username: ${currentUser.username}`, 195, 23, { align: "right" });
    doc.text(`Generated: ${new Date().toLocaleString()}`, 195, 29, { align: "right" });

    // Main Document Header
    doc.setFont("Helvetica", "bold");
    doc.setFontSize(14);
    doc.setTextColor(...primaryColor);
    doc.text("ACCOUNT TRANSACTION STATEMENT", 15, 54);

    doc.setFont("Helvetica", "normal");
    doc.setFontSize(9.5);
    doc.setTextColor(100, 100, 100);
    let filterText = `Scope: Last ${transactions.length} transactions`;
    if (scope === 'datewise') {
        filterText = `Filter: Date Range from ${startDate} to ${endDate}`;
    }
    doc.text(filterText, 15, 60);

    // Table Columns & Rows
    const columns = [
        { header: 'ID', dataKey: 'id' },
        { header: 'Date', dataKey: 'date' },
        { header: 'Description', dataKey: 'description' },
        { header: 'Category', dataKey: 'category' },
        { header: 'Type', dataKey: 'type' },
        { header: 'Amount', dataKey: 'amount' }
    ];

    const rows = transactions.map((tx) => {
        const sign = tx.type.toLowerCase() === 'credit' ? '+' : '-';
        return {
            id: `TX-${String(tx.id).padStart(5, '0')}`,
            date: tx.date,
            description: tx.description,
            category: tx.category,
            type: tx.type,
            amount: `${sign} Rs. ${tx.amount.toFixed(2)}`
        };
    });

    // Render AutoTable PDF layout
    doc.autoTable({
        columns: columns,
        body: rows,
        startY: 66,
        theme: 'striped',
        headStyles: {
            fillColor: primaryColor,
            textColor: [255, 255, 255],
            fontStyle: 'bold',
            halign: 'left'
        },
        bodyStyles: {
            fontSize: 8.5,
            textColor: [50, 50, 50]
        },
        columnStyles: {
            id: { cellWidth: 20 },
            date: { cellWidth: 32 },
            description: { cellWidth: 48 },
            category: { cellWidth: 32 },
            type: { cellWidth: 22 },
            amount: { cellWidth: 26, fontStyle: 'bold', halign: 'right' }
        },
        alternateRowStyles: {
            fillColor: [245, 247, 250]
        },
        didParseCell: function (data) {
            if (data.column.key === 'amount' && data.cell.section === 'body') {
                const textVal = data.cell.text[0];
                if (textVal.startsWith('+')) {
                    data.cell.styles.textColor = [0, 180, 80]; // Green
                } else if (textVal.startsWith('-')) {
                    data.cell.styles.textColor = [220, 50, 50]; // Red
                }
            }
        }
    });

    // Submit PDF data to backend to trigger native browser file download (bypasses Blob URL UUID download issues)
    const pdfBase64 = doc.output('datauristring').split(',')[1];
    document.getElementById('pdf-form-data').value = pdfBase64;
    document.getElementById('pdf-form-filename').value = `NidhiVani_Statement_${currentUser.username}_${Date.now()}.pdf`;
    document.getElementById('pdf-download-form').submit();
}

// Communicate voice speech inputs to the chat server
async function handleUserSpeech(text) {
    if (paymentModalState) return;
    if (!text || text.trim() === '' || !currentUser) return;

    const now = new Date();
    const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    // Create and append User Chat Bubble
    const userBubble = document.createElement('div');
    userBubble.className = 'chat-bubble user-bubble';

    const userTag = document.createElement('span');
    userTag.className = 'bubble-tag';
    userTag.textContent = 'You:';

    const userText = document.createElement('p');
    // Mask MPIN in chat bubble to prevent shoulder-surfing
    userText.textContent = /^\d{4}$/.test(text.trim()) ? '••••' : text;

    userBubble.appendChild(userTag);
    userBubble.appendChild(userText);

    // Add WhatsApp metadata row for user
    const userMeta = document.createElement('div');
    userMeta.className = 'whatsapp-meta-row';
    userMeta.innerHTML = `<span>${timeStr}</span><i class="fa-solid fa-check-double" style="color: #34b7f1; margin-left: 2px;"></i>`;
    userBubble.appendChild(userMeta);

    chatDisplay.appendChild(userBubble);

    // Create and append Assistant Chat Bubble (with loading status)
    const assistantBubble = document.createElement('div');
    assistantBubble.className = 'chat-bubble assistant-bubble';

    const assistantTag = document.createElement('span');
    assistantTag.className = 'bubble-tag';
    assistantTag.textContent = 'NidhiVani Assistant:';

    const assistantText = document.createElement('p');
    assistantText.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Thinking…';

    assistantBubble.appendChild(assistantTag);
    assistantBubble.appendChild(assistantText);

    // Add WhatsApp metadata row for assistant
    const assistantMeta = document.createElement('div');
    assistantMeta.className = 'whatsapp-meta-row';
    assistantMeta.innerHTML = `<span>${timeStr}</span>`;
    assistantBubble.appendChild(assistantMeta);

    chatDisplay.appendChild(assistantBubble);

    const scrollChatToBottom = () => {
        if (chatDisplay) chatDisplay.scrollTop = chatDisplay.scrollHeight;
    };
    scrollChatToBottom();

    const stillWorkingTimer = setTimeout(() => {
        if (assistantText && assistantText.textContent.trim() === 'Thinking…') {
            assistantText.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Still working…';
        }
    }, 4000);

    try {
        const response = await fetchWithAuth('/api/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                message: text,
                username: currentUser.username,
                language: selectedLanguage
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }

        const data = await response.json();

        // Update assistant tag to show active agent name
        if (data.active_agent) {
            assistantTag.textContent = `NidhiVani [${data.active_agent}]:`;
        } else {
            assistantTag.textContent = 'NidhiVani Assistant:';
        }

        // Render speech result in the specific bubble
        assistantText.innerHTML = formatAssistantResponse(data.response);
        scrollChatToBottom();
        updateDashboard(data.state);
        if (data.queried_transactions) {
            updateTransactionsTable(data.queried_transactions);
        }

        if (
            paymentModalState &&
            (!data.pending_transfer || (paymentModalState.pendingId && data.pending_id && data.pending_id !== paymentModalState.pendingId))
        ) {
            closePaymentFaceModal();
        }

        // Toggle payment approval modal or typed MPIN entry wrapper based on pending transaction state
        const pendingSummary = data.pending_transfer ? extractPendingTransferSummary(data.response) : null;
        if (
            data.pending_transfer &&
            data.pending_id &&
            data.required_approval &&
            pendingSummary &&
            !/^\d{4}$/.test(text.trim())
        ) {
            mpinInputWrapper.classList.add('hidden');
            typeMpinInput.value = '';
            openPaymentFaceModal({
                mode: 'chat',
                pendingId: data.pending_id,
                required: data.required_approval,
                reason: data.reason || null,
                rollingTotal: data.rolling_total || 0,
                faceOnlyMax: data.face_only_max || 5000,
                faceOnlyCap: data.face_only_cap || 10000,
                amount: pendingSummary.amount,
                recipientName: pendingSummary.recipientName,
                deferCountdown: true
            });
            const readAloud = isReadPaymentDetailsAloudEnabled();
            const spokenPrompt = readAloud
                ? getPaymentText('pm-cue-open-aloud', {
                    amount: formatPaymentAmountDisplay(pendingSummary.amount),
                    recipient: pendingSummary.recipientName
                })
                : getPaymentText('pm-cue-open-private');
            speakText(spokenPrompt, () => {
                onPaymentPromptSpoken();
            });
        } else {
            const textToSpeak = (!isReadPaymentDetailsAloudEnabled() && typeof data.speech_text === 'string' && data.speech_text)
                ? data.speech_text
                : data.response;
            speakText(textToSpeak);
            if (data.pending_transfer) {
                mpinInputWrapper.classList.remove('hidden');
                typeMpinInput.value = '';
                typeMpinInput.focus();
                scrollChatToBottom();
            } else {
                mpinInputWrapper.classList.add('hidden');
                typeMpinInput.value = '';
            }
        }

        // Handle forced logout if too many incorrect MPIN attempts
        if (data.logout) {
            // Stop speech recognition and recording status
            stopSpeechEngine();
            if (recognition) {
                try {
                    recognition.abort();
                } catch (e) {
                    console.error("Error aborting speech recognition:", e);
                }
            }

            // Disable UI inputs so user cannot perform actions
            if (micBtn) micBtn.disabled = true;
            if (mpinSubmitBtn) mpinSubmitBtn.disabled = true;
            if (mpinCancelBtn) mpinCancelBtn.disabled = true;
            if (typeMpinInput) typeMpinInput.disabled = true;

            // Create visual indicator without re-parsing innerHTML
            let secondsLeft = 5;
            const logoutDiv = document.createElement('div');
            logoutDiv.style.cssText = 'color: #ff4a4a; font-weight: bold; margin-top: 12px; font-size: 0.95rem; animation: textPulse 1.2s infinite ease-in-out;';
            const logoutIcon = document.createElement('i');
            logoutIcon.className = 'fa-solid fa-arrow-right-from-bracket';
            const logoutTextSpan = document.createElement('span');
            logoutTextSpan.id = `logout-countdown-msg-${Date.now()}`;
            logoutTextSpan.textContent = ` Logging out in ${secondsLeft} seconds...`;
            logoutDiv.appendChild(logoutIcon);
            logoutDiv.appendChild(logoutTextSpan);
            assistantText.appendChild(logoutDiv);
            scrollChatToBottom();

            const logoutInterval = setInterval(() => {
                secondsLeft--;
                if (logoutTextSpan) {
                    logoutTextSpan.textContent = ` Logging out in ${secondsLeft} seconds...`;
                }
                scrollChatToBottom();
                if (secondsLeft <= 0) {
                    clearInterval(logoutInterval);
                    logoutUser();
                }
            }, 1000);
        }

    } catch (error) {
        console.error('API Error:', error);
        assistantText.textContent = "Error communicating with NidhiVani AI ledger service.";
        scrollChatToBottom();
        speakText("I encountered an error communicating with the banking server.");
    } finally {
        clearTimeout(stillWorkingTimer);
    }
}

// Update the visual dashboard cards
function updateDashboard(state) {
    if (!state) return;

    updateValueWithAnimation(savingsBalanceEl, `₹${state.balances.savings.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);
    updateValueWithAnimation(checkingBalanceEl, `₹${state.balances.checking.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);

    if (state.fixed_deposits && state.fixed_deposits.length > 0) {
        const fd = state.fixed_deposits[0];
        updateValueWithAnimation(fdAmountEl, `₹${fd.principal_amount.toLocaleString('en-US', { minimumFractionDigits: 2 })}`);
        updateValueWithAnimation(fdTenureEl, fd.tenure);
        updateValueWithAnimation(fdRateEl, fd.interest_rate);
        updateValueWithAnimation(fdMaturityEl, fd.maturity_date);
        updateValueWithAnimation(fdStatusEl, fd.status);
        document.getElementById('fd-container').style.display = 'block';
    } else {
        // If user doesn't have an FD, hide/clear card metrics
        fdAmountEl.textContent = "₹0.00";
        fdTenureEl.textContent = "-";
        fdRateEl.textContent = "-";
        fdMaturityEl.textContent = "-";
        fdStatusEl.textContent = "-";
    }

    if (state.transactions) {
        updateTransactionsTable(state.transactions);
    }
}

let activeTransactions = [];
let voiceLedgerDirty = false;

function updateTransactionsTable(transactions) {
    activeTransactions = transactions || [];
    // Reset search input value when new transactions are loaded
    const txSearchInput = document.getElementById('tx-search-input');
    if (txSearchInput) {
        txSearchInput.value = '';
    }
    voiceLedgerDirty = true;
    renderFilteredTransactions(activeTransactions);
    if (typeof analyticsDashboardView !== 'undefined' && analyticsDashboardView && !analyticsDashboardView.classList.contains('hidden')) {
        renderAnalytics();
    }
}

function renderFilteredTransactions(transactions) {
    const voiceView = document.getElementById('voice-transaction-dashboard-view');
    const voiceVisible = voiceView && !voiceView.classList.contains('hidden');
    const bodies = [transactionsBody];
    if (voiceVisible) {
        bodies.push(document.getElementById('voice-transactions-body'));
        voiceLedgerDirty = false;
    }

    bodies.forEach(body => {
        if (!body) return;
        body.innerHTML = '';

        if (transactions.length === 0) {
            const emptyRow = document.createElement('tr');
            emptyRow.innerHTML = `<td colspan="5" style="text-align: center; color: var(--text-secondary); padding: 2rem;">No matching transactions found</td>`;
            body.appendChild(emptyRow);
            return;
        }

        const fragment = document.createDocumentFragment();
        transactions.forEach(tx => {
            const row = document.createElement('tr');
            const amountClass = tx.type.toLowerCase() === 'credit' ? 'credit' : 'debit';
            const sign = tx.type.toLowerCase() === 'credit' ? '+' : '-';

            const dateTd = document.createElement('td');
            dateTd.textContent = tx.date ?? '';

            const descTd = document.createElement('td');
            const descStrong = document.createElement('strong');
            descStrong.textContent = tx.description ?? '';
            descTd.appendChild(descStrong);

            const catTd = document.createElement('td');
            catTd.textContent = tx.category ?? '';

            const typeTd = document.createElement('td');
            const typeBadge = document.createElement('span');
            typeBadge.className = `tx-type-badge ${amountClass}`;
            typeBadge.textContent = tx.type ?? '';
            typeTd.appendChild(typeBadge);

            const amountTd = document.createElement('td');
            amountTd.className = `text-right tx-amount ${amountClass}`;
            amountTd.textContent = `${sign}₹${Number(tx.amount).toFixed(2)}`;

            row.append(dateTd, descTd, catTd, typeTd, amountTd);
            fragment.appendChild(row);
        });
        body.appendChild(fragment);
    });
}

function updateValueWithAnimation(element, newValue) {
    const isBalance = element.id === 'savings-balance' || element.id === 'checking-balance' || element.id === 'fd-amount';

    if (isBalance) {
        element.dataset.realValue = newValue;
        const isVisible = balancesVisible[element.id];
        const displayValue = isVisible ? newValue : '₹ ••••••';

        if (element.textContent !== displayValue) {
            element.textContent = displayValue;
            const cardParent = element.closest('.card');
            if (cardParent) {
                cardParent.classList.remove('flash-update');
                void cardParent.offsetWidth;
                cardParent.classList.add('flash-update');
            }
        }
    } else {
        if (element.textContent !== newValue) {
            element.textContent = newValue;
            const cardParent = element.closest('.card');
            if (cardParent) {
                cardParent.classList.remove('flash-update');
                void cardParent.offsetWidth;
                cardParent.classList.add('flash-update');
            }
        }
    }
}

function logPerfMetric(label, elapsedMs) {
    try {
        if (localStorage.getItem('debugPerf') === '1') {
            console.info(`[perf] ${label}_ms=${elapsedMs.toFixed(2)}`);
        }
    } catch (_) {}
}

// Load initial state for specific user session
async function fetchInitialState(username, perfLabel = '') {
    const t0 = performance.now();
    try {
        const response = await fetchWithAuth(`/api/state?username=${encodeURIComponent(username)}`);
        if (response.ok) {
            const state = await response.json();
            updateDashboard(state);

            apiStatusEl.className = "api-status connected";
            apiStatusEl.querySelector('.status-text').textContent = "Online";
            if (perfLabel) {
                logPerfMetric(perfLabel, performance.now() - t0);
            }
        }
    } catch (error) {
        console.error("Could not reach backend:", error);
        apiStatusEl.className = "api-status";
        apiStatusEl.querySelector('.status-text').textContent = "Offline";
    }
}

// App Startup Orchestration
window.addEventListener('DOMContentLoaded', () => {
    // Bind toggle balance visibility buttons
    document.querySelectorAll('.toggle-balance-visibility').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const targetId = btn.dataset.target;
            const targetEl = document.getElementById(targetId);
            if (!targetEl) return;

            balancesVisible[targetId] = !balancesVisible[targetId];

            if (balancesVisible[targetId]) {
                // Currently visible, show actual value and set eye icon
                targetEl.textContent = targetEl.dataset.realValue || '₹0.00';
                btn.classList.remove('fa-eye-slash');
                btn.classList.add('fa-eye');
            } else {
                // Currently hidden, mask value and set eye-slash icon
                targetEl.textContent = '₹ ••••••';
                btn.classList.remove('fa-eye');
                btn.classList.add('fa-eye-slash');
            }
        });
    });

    // Bind user profile icon click to show full name tooltip
    const profileIcon = document.getElementById('user-profile-icon');
    const nameTooltip = document.getElementById('full-name-tooltip');
    if (profileIcon && nameTooltip) {
        profileIcon.addEventListener('click', (e) => {
            e.stopPropagation();
            if (nameTooltip.classList.contains('hidden')) {
                nameTooltip.textContent = currentUser ? currentUser.name : 'User Profile';
                nameTooltip.classList.remove('hidden');
            } else {
                nameTooltip.classList.add('hidden');
            }
        });

        // Hide tooltip if clicked anywhere else
        document.addEventListener('click', () => {
            nameTooltip.classList.add('hidden');
        });
    }

    const appLanguageSelector = document.getElementById('app-language-selector');
    if (appLanguageSelector) {
        appLanguageSelector.value = selectedLanguage;
        appLanguageSelector.addEventListener('change', (e) => {
            selectedLanguage = e.target.value;
            localStorage.setItem('appLanguage', selectedLanguage);
            translateUI();

            if (selectedLanguage === 'hi-IN') {
                speakText("भाषा बदलकर हिंदी कर दी गई है।");
            } else if (selectedLanguage === 'mr-IN') {
                speakText("भाषा बदलून मराठी करण्यात आली आहे.");
            } else {
                speakText("Language changed to English.");
            }
        });
    }
    translateUI();

    // Bind transaction search inputs listener
    const txSearchInput = document.getElementById('tx-search-input');
    const voiceTxSearchInput = document.getElementById('voice-tx-search-input');

    const handleSearchInput = (e) => {
        const query = e.target.value.toLowerCase().trim();

        // Sync values across inputs
        if (txSearchInput && e.target === voiceTxSearchInput) txSearchInput.value = e.target.value;
        if (voiceTxSearchInput && e.target === txSearchInput) voiceTxSearchInput.value = e.target.value;

        if (!query) {
            renderFilteredTransactions(activeTransactions);
            return;
        }
        const filtered = activeTransactions.filter(tx => {
            return (
                (tx.date && tx.date.toLowerCase().includes(query)) ||
                (tx.description && tx.description.toLowerCase().includes(query)) ||
                (tx.category && tx.category.toLowerCase().includes(query)) ||
                (tx.type && tx.type.toLowerCase().includes(query)) ||
                (tx.amount && tx.amount.toString().includes(query))
            );
        });
        renderFilteredTransactions(filtered);
    };

    if (txSearchInput) {
        txSearchInput.addEventListener('input', handleSearchInput);
    }
    if (voiceTxSearchInput) {
        voiceTxSearchInput.addEventListener('input', handleSearchInput);
    }

    const session = sessionStorage.getItem('currentUser');
    if (session) {
        currentUser = JSON.parse(session);
        loginUser(currentUser.username, currentUser.name, false);
    } else {
        // Show auth, hide dashboard
        authContainer.classList.remove('hidden');
        dashboardContainer.classList.add('hidden');
        userProfile.classList.add('hidden');
        syncRememberedUserUI();

        // Query ping to check API connection
        fetch('/api/state?username=alice')
            .then(res => {
                if (res.status === 200 || res.status === 401 || res.status === 403) {
                    apiStatusEl.className = "api-status connected";
                    apiStatusEl.querySelector('.status-text').textContent = "Online";
                }
            })
            .catch(() => {
                apiStatusEl.className = "api-status";
                apiStatusEl.querySelector('.status-text').textContent = "Offline";
            });
    }
});

function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

// Helper to format assistant responses, converting markdown tables to styled HTML tables
function formatAssistantResponse(text) {
    if (!text) return "";

    // Escape the entire raw text first so only our own markup tags are ever emitted
    const safeText = escapeHtml(text);

    // Check if the text contains a markdown table structure
    if (safeText.includes('|') && safeText.includes('\n|')) {
        const lines = safeText.split('\n');
        let inTable = false;
        let htmlResult = [];
        let tableHtml = [];

        for (let i = 0; i < lines.length; i++) {
            const line = lines[i].trim();
            if (line.startsWith('|') && line.endsWith('|')) {
                if (!inTable) {
                    inTable = true;
                    tableHtml.push('<div class="chat-table-wrapper"><table class="chat-tx-table">');
                }

                // Skip separator rows like |:---|---|
                if (line.includes('---')) continue;

                const cells = line.split('|').slice(1, -1).map(c => c.trim().replace(/\*\*/g, ''));
                tableHtml.push('<tr>');
                cells.forEach(cell => {
                    const tag = tableHtml.length === 2 ? 'th' : 'td'; // First row is header

                    // Determine amount highlighting if credit/debit sign
                    let cellClass = "";
                    if (tag === 'td') {
                        if (cell.startsWith('+')) cellClass = 'class="credit"';
                        else if (cell.startsWith('-')) cellClass = 'class="debit"';
                    }

                    tableHtml.push(`<${tag} ${cellClass}>${cell}</${tag}>`);
                });
                tableHtml.push('</tr>');
            } else {
                if (inTable) {
                    inTable = false;
                    tableHtml.push('</table></div>');
                    htmlResult.push(tableHtml.join(''));
                    tableHtml = [];
                }
                // Apply inline bold on already-escaped text
                const parsedLine = line.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
                htmlResult.push(parsedLine ? `<p>${parsedLine}</p>` : '<br>');
            }
        }
        if (inTable) {
            tableHtml.push('</table></div>');
            htmlResult.push(tableHtml.join(''));
        }
        return htmlResult.join('');
    }

    // Fallback: apply bold and line breaks to already-escaped text
    return safeText
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n/g, '<br>');
}

// --- Voice 2FA Verification Flow ---

const voice2FAModal = document.getElementById('voice-2fa-modal');
const closeVoice2FAModalBtn = document.getElementById('close-voice-2fa-modal');
const cancelVoice2FABtn = document.getElementById('cancel-voice-2fa-btn');
const voice2FAMicBtn = document.getElementById('voice-2fa-mic-btn');
const voice2FAStatus = document.getElementById('voice-2fa-status');
const voice2FAPassphrasePrompt = document.getElementById('voice-2fa-passphrase-prompt');

const hideVoice2FAModal = () => {
    voice2FAModal.classList.add('hidden');
    stopSpeechEngine();
    pending2FAUser = null;
};

if (closeVoice2FAModalBtn) closeVoice2FAModalBtn.addEventListener('click', hideVoice2FAModal);
if (cancelVoice2FABtn) cancelVoice2FABtn.addEventListener('click', hideVoice2FAModal);

voice2FAModal.addEventListener('click', (e) => {
    if (e.target === voice2FAModal) {
        hideVoice2FAModal();
    }
});

voice2FAMicBtn.addEventListener('click', async () => {
    if (!recognition) return;
    if (isVoice2FARecording) {
        recognition.stop();
    } else {
        window.speechSynthesis.cancel();
        activeSpeechMode = 'voice2fa';
        isVoice2FARecording = true;
        voice2FAMicBtn.parentElement.classList.add('listening');
        const icon = document.getElementById('voice-2fa-mic-icon');
        if (icon) icon.className = 'fa-solid fa-square';
        voice2FAStatus.className = 'voice-2fa-status';
        voice2FAStatus.textContent = "Listening to passphrase...";

        await startAudioRecording();
        recognition.lang = selectedLanguage;
        recognition.start();
    }
});

async function handleVoice2FA(text, base64Audio) {
    if (!text || text.trim() === '') {
        voice2FAStatus.textContent = "No voice heard. Try again.";
        return;
    }
    voice2FAStatus.className = 'voice-2fa-status processing';
    voice2FAStatus.textContent = `Verifying passphrase...`;

    try {
        const response = await fetch('/api/voice-login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                username: pending2FAUser.username,
                passphrase: text,
                voice_audio_base64: base64Audio,
                voice_audio_mime: voiceAudioMime
            })
        });

        const data = await response.json();
        if (data.success) {
            voice2FAStatus.className = 'voice-2fa-status success';
            voice2FAStatus.textContent = data.message || "Voice verified!";
            speakText(`Voice verification successful. Welcome back, ${data.name}!`);
            if (data.token) {
                sessionStorage.setItem('accessToken', data.token);
            }
            setTimeout(() => {
                hideVoice2FAModal();
                loginUser(data.username, data.name);
            }, 1500);
        } else {
            voice2FAStatus.className = 'voice-2fa-status error';
            voice2FAStatus.textContent = data.message || "Voice print mismatch.";
            speakText(data.message || "Access denied. Voice print not recognized.");
        }
    } catch (err) {
        console.error(err);
        voice2FAStatus.className = 'voice-2fa-status error';
        voice2FAStatus.textContent = "Auth server offline.";
        speakText("Biometric verification server offline.");
    }
}

// --- Password Reset & Settings UI Logic ---
const resetPasswordModal = document.getElementById('reset-password-modal');
const closeResetModalBtn = document.getElementById('close-reset-modal');
const cancelResetBtn = document.getElementById('cancel-reset-btn');
const resetPasswordForm = document.getElementById('reset-password-form');
const resetUsernameGroup = document.getElementById('reset-username-group');
const resetUsernameInput = document.getElementById('reset-username');
const resetGetQuestionBtn = document.getElementById('reset-get-question-btn');
const resetQAGroup = document.getElementById('reset-qa-group');
const resetQuestionText = document.getElementById('reset-question-text');
const resetAnswerInput = document.getElementById('reset-answer');
const resetNewPasswordInput = document.getElementById('reset-new-password');
const submitResetBtn = document.getElementById('submit-reset-btn');
const forgotPasswordLink = document.getElementById('forgot-password-link');
const dropdownResetBtn = document.getElementById('dropdown-reset-password-btn');

const showResetModal = (isLoggedIn = false) => {
    if (resetPasswordModal) {
        resetPasswordModal.classList.remove('hidden');
    }
    const resetErrorEl = document.getElementById('reset-error-msg');
    if (resetErrorEl) {
        resetErrorEl.textContent = '';
        resetErrorEl.classList.add('hidden');
    }
    if (resetPasswordForm) {
        resetPasswordForm.reset();
    }
    if (resetQAGroup) {
        resetQAGroup.classList.add('hidden');
    }
    if (submitResetBtn) {
        submitResetBtn.classList.add('hidden');
    }

    if (isLoggedIn && currentUser) {
        if (resetUsernameInput) resetUsernameInput.value = currentUser.username;
        if (resetUsernameGroup) resetUsernameGroup.classList.add('hidden');
        if (resetGetQuestionBtn) resetGetQuestionBtn.classList.add('hidden');

        // Auto fetch question
        fetchSecurityQuestion(currentUser.username);
    } else {
        if (resetUsernameGroup) resetUsernameGroup.classList.remove('hidden');
        if (resetGetQuestionBtn) resetGetQuestionBtn.classList.remove('hidden');
        if (resetUsernameInput) resetUsernameInput.value = '';
    }
};

const hideResetModal = () => {
    if (resetPasswordModal) {
        resetPasswordModal.classList.add('hidden');
    }
};

if (closeResetModalBtn) closeResetModalBtn.addEventListener('click', hideResetModal);
if (cancelResetBtn) cancelResetBtn.addEventListener('click', hideResetModal);

async function fetchSecurityQuestion(username) {
    if (!username || username.trim() === '') {
        alert("Please enter a username.");
        return;
    }

    try {
        const response = await fetch(`/api/forgot-password/get-question?username=${encodeURIComponent(username)}`);
        if (!response.ok) {
            const err = await response.json();
            alert(err.detail || "Failed to fetch security question.");
            return;
        }

        const data = await response.json();
        if (data.success) {
            if (resetQuestionText) resetQuestionText.textContent = data.question;
            if (resetQAGroup) resetQAGroup.classList.remove('hidden');
            if (submitResetBtn) submitResetBtn.classList.remove('hidden');
            if (resetGetQuestionBtn && !currentUser) {
                resetGetQuestionBtn.classList.add('hidden');
            }
        }
    } catch (err) {
        console.error(err);
        alert("Error connecting to server.");
    }
}

if (resetPasswordForm) {
    resetPasswordForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const resetErrorEl = document.getElementById('reset-error-msg');
        if (resetErrorEl) {
            resetErrorEl.textContent = '';
            resetErrorEl.classList.add('hidden');
        }

        const username = resetUsernameInput ? resetUsernameInput.value.trim() : '';
        const answer = resetAnswerInput ? resetAnswerInput.value.trim() : '';
        const newPassword = resetNewPasswordInput ? resetNewPasswordInput.value : '';

        if (!username || !answer || !newPassword) {
            alert("All fields are required.");
            return;
        }

        try {
            const response = await fetch('/api/forgot-password/reset', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    username: username,
                    security_answer: answer,
                    new_password: newPassword,
                    language: selectedLanguage
                })
            });

            if (!response.ok) {
                const err = await response.json();
                const msg = err.detail || "Failed to reset password.";
                if (resetErrorEl) {
                    resetErrorEl.textContent = msg;
                    resetErrorEl.classList.remove('hidden');
                }
                alert(msg);
                return;
            }

            const data = await response.json();
            if (data.success) {
                alert("Password reset successfully! Please log in with your new password.");
                hideResetModal();
                // If logged in, logout user so they re-login
                if (currentUser) {
                    logoutUser();
                }
            }
        } catch (err) {
            console.error(err);
            alert("Error communicating with server.");
        }
    });
}

// --- Voice Phrase Reset Section ---
const resetVoiceModal = document.getElementById('reset-voice-modal');
const closeVoiceModalBtn = document.getElementById('close-voice-modal');
const cancelVoiceResetBtn = document.getElementById('cancel-voice-reset-btn');
const dropdownResetVoiceBtn = document.getElementById('dropdown-reset-voice-btn');
const resetVoiceForm = document.getElementById('reset-voice-form');
const dictateResetVoiceBtn = document.getElementById('dictate-reset-voice-btn');

const resetVoiceUsernameInput = document.getElementById('reset-voice-username');
const resetVoiceQuestionText = document.getElementById('reset-voice-question-text');
const resetVoiceAnswerInput = document.getElementById('reset-voice-answer');
const resetVoicePassphraseInput = document.getElementById('reset-voice-passphrase');
const resetVoiceEnrollmentBadge = document.getElementById('reset-voice-enrollment-badge');

const showResetVoiceModal = () => {
    if (resetVoiceModal) {
        resetVoiceModal.classList.remove('hidden');
    }
    if (resetVoiceForm) {
        resetVoiceForm.reset();
    }
    if (resetVoiceEnrollmentBadge) {
        resetVoiceEnrollmentBadge.className = 'voice-enrollment-badge';
        resetVoiceEnrollmentBadge.innerHTML = '';
    }
    resetVoiceAudioBase64 = null;
    resetVoiceAudioMime = null;

    if (currentUser) {
        if (resetVoiceUsernameInput) resetVoiceUsernameInput.value = currentUser.username;
        // Fetch security question
        fetchVoiceResetSecurityQuestion(currentUser.username);
    }
};

const hideResetVoiceModal = () => {
    if (resetVoiceModal) {
        resetVoiceModal.classList.add('hidden');
    }
    stopSpeechEngine();
};

if (dropdownResetVoiceBtn) dropdownResetVoiceBtn.addEventListener('click', () => {
    showResetVoiceModal();
    // Dismiss settings dropdown
    if (settingsDropdown) settingsDropdown.classList.add('hidden');
});

if (closeVoiceModalBtn) closeVoiceModalBtn.addEventListener('click', hideResetVoiceModal);
if (cancelVoiceResetBtn) cancelVoiceResetBtn.addEventListener('click', hideResetVoiceModal);

if (resetVoiceModal) {
    resetVoiceModal.addEventListener('click', (e) => {
        if (e.target === resetVoiceModal) {
            hideResetVoiceModal();
        }
    });
}

async function fetchVoiceResetSecurityQuestion(username) {
    try {
        const response = await fetch(`/api/forgot-password/get-question?username=${encodeURIComponent(username)}`);
        if (!response.ok) {
            const err = await response.json();
            alert(err.detail || "Failed to fetch security question.");
            return;
        }

        const data = await response.json();
        if (data.success) {
            if (resetVoiceQuestionText) resetVoiceQuestionText.textContent = data.question;
        }
    } catch (err) {
        console.error(err);
        alert("Error connecting to server.");
    }
}

// Dictate button for Reset Voice Phrase modal
if (dictateResetVoiceBtn) {
    dictateResetVoiceBtn.addEventListener('click', async () => {
        if (!recognition) return;
        if (isResetVoiceRecording) {
            recognition.stop();
        } else {
            window.speechSynthesis.cancel();
            activeSpeechMode = 'dictate_reset_voice';
            isResetVoiceRecording = true;
            dictateResetVoiceBtn.classList.add('listening');

            if (resetVoiceEnrollmentBadge) {
                resetVoiceEnrollmentBadge.className = 'voice-enrollment-badge info';
                resetVoiceEnrollmentBadge.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Listening for passphrase...';
            }

            await startAudioRecording();
            recognition.lang = selectedLanguage;
            recognition.start();
        }
    });
}

function handleResetVoiceDictate(text, base64Audio) {
    if (!text || text.trim() === '') return;
    const phrase = text.replace(/[.!?]/g, '').trim().toLowerCase();
    if (resetVoicePassphraseInput) resetVoicePassphraseInput.value = phrase;

    resetVoiceAudioBase64 = base64Audio;
    resetVoiceAudioMime = voiceAudioMime;

    if (resetVoiceEnrollmentBadge) {
        resetVoiceEnrollmentBadge.className = 'voice-enrollment-badge success';
        resetVoiceEnrollmentBadge.innerHTML = '<i class="fa-solid fa-circle-check"></i> Voice print captured successfully!';
    }

    speakText(`Recorded passphrase and captured voice print successfully.`);
}

if (resetVoiceForm) {
    resetVoiceForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        const username = resetVoiceUsernameInput ? resetVoiceUsernameInput.value.trim() : '';
        const answer = resetVoiceAnswerInput ? resetVoiceAnswerInput.value.trim() : '';
        const newPhrase = resetVoicePassphraseInput ? resetVoicePassphraseInput.value.trim() : '';
        const mpinEl = document.getElementById('reset-voice-mpin');
        const mpin = mpinEl ? mpinEl.value : '';

        if (!username || !answer || !newPhrase || !mpin) {
            alert("All fields are required.");
            return;
        }

        // New voice print recording is optional, so we bypass this validation.

        try {
            const response = await fetchWithAuth('/api/settings/reset-voice', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    username: username,
                    security_answer: answer,
                    mpin: mpin,
                    new_voice_phrase: newPhrase,
                    voice_audio_base64: resetVoiceAudioBase64,
                    voice_audio_mime: resetVoiceAudioMime
                })
            });

            if (!response.ok) {
                const err = await response.json();
                alert(err.detail || "Failed to reset voice phrase.");
                return;
            }

            const data = await response.json();
            if (data.success) {
                alert("Voice phrase reset successfully!");
                if (resetVoiceAnswerInput) resetVoiceAnswerInput.value = '';
                if (resetVoicePassphraseInput) resetVoicePassphraseInput.value = '';
                if (mpinEl) mpinEl.value = '';
                hideResetVoiceModal();
            }
        } catch (err) {
            console.error(err);
            alert("Error communicating with server.");
        }
    });
}

const READ_PAYMENT_DETAILS_STORAGE_KEY = 'readPaymentDetailsAloud';

function isReadPaymentDetailsAloudEnabled() {
    try {
        return localStorage.getItem(READ_PAYMENT_DETAILS_STORAGE_KEY) === 'true';
    } catch (_) {
        return false;
    }
}

// Toggle settings dropdown
const settingsBtn = document.getElementById('settings-btn');
const settingsDropdown = document.getElementById('settings-dropdown');
const readPaymentDetailsCheckbox = document.getElementById('setting-read-payment-details');
const readPaymentDetailsLabel = document.getElementById('lbl-setting-read-payment-details');

if (readPaymentDetailsCheckbox) {
    readPaymentDetailsCheckbox.checked = isReadPaymentDetailsAloudEnabled();
    readPaymentDetailsCheckbox.addEventListener('change', (e) => {
        e.stopPropagation();
        try {
            localStorage.setItem(READ_PAYMENT_DETAILS_STORAGE_KEY, readPaymentDetailsCheckbox.checked ? 'true' : 'false');
        } catch (_) {}
    });
}
if (readPaymentDetailsLabel) {
    readPaymentDetailsLabel.addEventListener('click', (e) => {
        e.stopPropagation();
    });
}

if (settingsBtn && settingsDropdown) {
    settingsBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        settingsDropdown.classList.toggle('hidden');
    });

    document.addEventListener('click', (e) => {
        if (!settingsDropdown.classList.contains('hidden')) {
            settingsDropdown.classList.add('hidden');
        }
    });
}

// Reset from Settings dropdown
if (dropdownResetBtn) {
    dropdownResetBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (settingsDropdown) settingsDropdown.classList.add('hidden');
        showResetModal(true);
    });
}

// Forgot Password link click
if (forgotPasswordLink) {
    forgotPasswordLink.addEventListener('click', (e) => {
        e.preventDefault();
        showResetModal(false);
    });
}

// Fetch question button click
if (resetGetQuestionBtn) {
    resetGetQuestionBtn.addEventListener('click', () => {
        if (resetUsernameInput) {
            fetchSecurityQuestion(resetUsernameInput.value.trim());
        }
    });
}

// --- Quick Transfer / Payment Logic ---
async function populatePaymentRecipients(username) {
    const recipientSelect = document.getElementById('payment-recipient');
    if (!recipientSelect) return;

    const lang = selectedLanguage;
    const langData = translations[lang] || translations['en-IN'];
    const defaultText = langData['option-select-recipient'] || 'Select Recipient';
    recipientSelect.innerHTML = `<option value="" disabled selected>${defaultText}</option>`;

    try {
        const response = await fetchWithAuth(`/api/users?exclude=${encodeURIComponent(username)}`);
        if (!response.ok) {
            console.error("Failed to load recipients list.");
            return;
        }

        const users = await response.json();
        users.forEach(u => {
            const opt = document.createElement('option');
            opt.value = u.username;
            opt.textContent = `${u.name} (@${u.username})`;
            recipientSelect.appendChild(opt);
        });
    } catch (err) {
        console.error("Error fetching recipients:", err);
    }
}

const dashboardPaymentForm = document.getElementById('dashboard-payment-form');
const paymentMpinGroup = document.getElementById('payment-mpin-group');
const paymentMpinInput = document.getElementById('payment-mpin');
const paymentFormStatus = document.getElementById('payment-form-status');
const paymentSubmitBtn = document.getElementById('payment-submit-btn');

function setQuickTransferMpinFallback(enabled, noticeText = '') {
    if (!paymentMpinGroup || !paymentMpinInput) return;
    if (enabled) {
        paymentMpinGroup.classList.remove('hidden');
        paymentMpinInput.value = '';
        if (paymentFormStatus) {
            if (noticeText) {
                paymentFormStatus.textContent = noticeText;
                paymentFormStatus.className = 'face-login-status error';
                paymentFormStatus.classList.remove('hidden');
            } else {
                paymentFormStatus.textContent = '';
                paymentFormStatus.classList.add('hidden');
            }
        }
        paymentMpinInput.focus();
    } else {
        paymentMpinGroup.classList.add('hidden');
        paymentMpinInput.value = '';
        if (paymentFormStatus) {
            paymentFormStatus.textContent = '';
            paymentFormStatus.classList.add('hidden');
        }
    }
}

if (dashboardPaymentForm) {
    dashboardPaymentForm.addEventListener('submit', async (e) => {
        e.preventDefault();

        if (!currentUser) {
            alert("You must be logged in.");
            return;
        }

        const recipientSelect = document.getElementById('payment-recipient');
        const recipient = recipientSelect ? recipientSelect.value : '';
        const source = document.getElementById('payment-source').value;
        const amount = parseFloat(document.getElementById('payment-amount').value);

        if (!recipient || !source || isNaN(amount) || amount <= 0) {
            alert("Please complete all payment fields.");
            return;
        }

        const fallbackActive = paymentMpinGroup && !paymentMpinGroup.classList.contains('hidden');

        if (!fallbackActive) {
            if (paymentSubmitBtn) paymentSubmitBtn.disabled = true;
            try {
                const reqResp = await fetchWithAuth(
                    `/api/payments/approval-requirements?amount=${encodeURIComponent(amount)}`
                );
                if (!reqResp.ok) {
                    let err = {};
                    try { err = await reqResp.json(); } catch (_) {}
                    alert(err.detail || "Unable to verify payment approval requirements.");
                    if (paymentSubmitBtn) paymentSubmitBtn.disabled = false;
                    return;
                }
                const reqData = await reqResp.json();
                const selectedOpt = recipientSelect.options[recipientSelect.selectedIndex];
                const recipientName = selectedOpt ? selectedOpt.textContent.trim() : recipient;
                openPaymentFaceModal({
                    mode: 'quick_transfer',
                    recipientUsername: recipient,
                    recipientName,
                    sourceAccount: source,
                    amount,
                    required: reqData.required || 'face',
                    reason: reqData.reason || null,
                    rollingTotal: reqData.rolling_total || 0,
                    faceOnlyMax: reqData.face_only_max || 5000,
                    faceOnlyCap: reqData.face_only_cap || 10000,
                    deferCountdown: false
                });
            } catch (err) {
                console.error("Approval requirements error:", err);
                alert("Error connecting to banking server.");
                if (paymentSubmitBtn) paymentSubmitBtn.disabled = false;
            }
            return;
        }

        const mpin = paymentMpinInput ? paymentMpinInput.value.trim() : '';
        if (!/^\d{4}$/.test(mpin)) {
            alert(getPaymentText('pm-invalid-mpin'));
            return;
        }

        if (paymentSubmitBtn) paymentSubmitBtn.disabled = true;
        try {
            const response = await fetchWithAuth('/api/payments/transfer', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    username: currentUser.username,
                    recipient_username: recipient,
                    amount: amount,
                    source_account: source,
                    mpin: mpin
                })
            });

            if (!response.ok) {
                const err = await response.json();
                alert(err.detail || "Payment failed.");
                return;
            }

            const data = await response.json();
            if (data.success) {
                if ('speechSynthesis' in window) window.speechSynthesis.cancel();
                alert(data.message || "Payment completed successfully!");
                const recSelect = document.getElementById('payment-recipient');
                const recLabel = (recSelect && recSelect.selectedIndex >= 0) ? recSelect.options[recSelect.selectedIndex].textContent : recipient;
                speakText(getPaymentText('pm-done-summary', {
                    amount: formatPaymentAmountDisplay(amount),
                    recipient: recLabel
                }));

                document.getElementById('payment-amount').value = '';
                document.getElementById('payment-recipient').value = '';
                setQuickTransferMpinFallback(false);

                fetchInitialState(currentUser.username, 'recent_transactions_refresh');
            }
        } catch (err) {
            console.error(err);
            alert("Error connecting to banking server.");
        } finally {
            if (paymentMpinInput) paymentMpinInput.value = '';
            if (paymentSubmitBtn) paymentSubmitBtn.disabled = false;
        }
    });
}

// --- Analytics & Charts Dashboard Logic ---

// Chart instances
let spendingTrendChart = null;
let spendingCategoryChart = null;
let incomeExpenseChart = null;

// Tab bindings & Multi-page Routing Logic
const tabSummaryBtn = document.getElementById('tab-summary-btn');
const tabAnalyticsBtn = document.getElementById('tab-analytics-btn');
const tabVoiceBtn = document.getElementById('tab-voice-btn');
const tabKnowledgeBtn = document.getElementById('tab-knowledge-btn');

const mainDashboardView = document.getElementById('main-dashboard-view');
const analyticsDashboardView = document.getElementById('analytics-dashboard-view');
const voiceTransactionDashboardView = document.getElementById('voice-transaction-dashboard-view');
const knowledgeDashboardView = document.getElementById('knowledge-dashboard-view');

const floatingMicBtn = document.getElementById('floating-mic-btn');

function updateFloatingMicVisibility() {
    if (!currentUser) {
        if (floatingMicBtn) floatingMicBtn.classList.add('hidden');
        return;
    }
    if (tabVoiceBtn && tabVoiceBtn.classList.contains('active')) {
        if (floatingMicBtn) floatingMicBtn.classList.add('hidden');
    } else {
        if (floatingMicBtn) floatingMicBtn.classList.remove('hidden');
    }
}

function switchDashboardTab(activeTabId) {
    const tabs = [
        { btn: tabSummaryBtn, view: mainDashboardView },
        { btn: tabAnalyticsBtn, view: analyticsDashboardView },
        { btn: tabVoiceBtn, view: voiceTransactionDashboardView },
        { btn: tabKnowledgeBtn, view: knowledgeDashboardView }
    ];

    tabs.forEach(t => {
        if (t.btn && t.view) {
            if (t.btn.id === activeTabId) {
                t.btn.classList.add('active');
                t.view.classList.remove('hidden');
            } else {
                t.btn.classList.remove('active');
                t.view.classList.add('hidden');
            }
        }
    });

    if (activeTabId === 'tab-analytics-btn') {
        renderAnalytics();
    } else if (activeTabId === 'tab-voice-btn') {
        const t0 = performance.now();
        if (voiceLedgerDirty) {
            renderFilteredTransactions(activeTransactions);
        }
        logPerfMetric('voice_transactions_ledger_open', performance.now() - t0);
    }

    updateFloatingMicVisibility();
}

if (tabSummaryBtn) tabSummaryBtn.addEventListener('click', () => switchDashboardTab('tab-summary-btn'));
if (tabAnalyticsBtn) tabAnalyticsBtn.addEventListener('click', () => switchDashboardTab('tab-analytics-btn'));
if (tabVoiceBtn) tabVoiceBtn.addEventListener('click', () => switchDashboardTab('tab-voice-btn'));
if (tabKnowledgeBtn) tabKnowledgeBtn.addEventListener('click', () => switchDashboardTab('tab-knowledge-btn'));

// Floating Action Button Listener
if (floatingMicBtn) {
    floatingMicBtn.addEventListener('click', () => {
        switchDashboardTab('tab-voice-btn');
        // Let user speech trigger mic activation
        if (micBtn && !isRecording) {
            setTimeout(() => {
                micBtn.click();
            }, 150);
        }
    });
}

// Suggested prompt buttons click binding (Knowledge page)
document.querySelectorAll('.k-prompt-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        let cmd = btn.getAttribute('data-command');
        if (!cmd) {
            cmd = btn.innerText.replace(/"/g, '').trim();
        }
        if (cmd) {
            switchDashboardTab('tab-voice-btn');
            handleUserSpeech(cmd);
        }
    });
});



// Voice Page pdf statement download listener
const voiceStatementModalBtn = document.getElementById('voice-statement-modal-btn');
if (voiceStatementModalBtn) {
    voiceStatementModalBtn.addEventListener('click', () => {
        statementModal.classList.remove('hidden');
        statementForm.reset();
        dateRangeInputs.classList.add('hidden');
        statementStartDate.value = '';
        statementEndDate.value = '';
    });
}

// Support Desk Query Form Form submission listener
const knowledgeQueryForm = document.getElementById('knowledge-query-form');
const kQueryInput = document.getElementById('k-query-input');
const kResponseBox = document.getElementById('k-response-box');
const kResponseBody = document.getElementById('k-response-body');

if (knowledgeQueryForm) {
    knowledgeQueryForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const text = kQueryInput.value.trim();
        if (!text || !currentUser) return;

        kResponseBox.classList.remove('hidden');
        kResponseBody.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Support Specialist is processing...';

        try {
            const response = await fetchWithAuth('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    message: text,
                    username: currentUser.username,
                    language: selectedLanguage
                })
            });

            if (response.ok) {
                const data = await response.json();
                kResponseBody.innerHTML = formatAssistantResponse(data.response);
                speakText(data.response);
                updateDashboard(data.state);
            } else {
                kResponseBody.textContent = "Error communicating with NidhiVani AI server.";
            }
        } catch (err) {
            console.error(err);
            kResponseBody.textContent = "Unable to connect to the banking support server.";
        }
    });
}

// Filter inputs bindings
const durationFilter = document.getElementById('chart-duration-filter');
const customDateFilters = document.getElementById('custom-date-filters');
const chartStartDate = document.getElementById('chart-start-date');
const chartEndDate = document.getElementById('chart-end-date');
const categoryFilter = document.getElementById('chart-category-filter');
const typeFilter = document.getElementById('chart-type-filter');
const resetAnalyticsFiltersBtn = document.getElementById('reset-analytics-filters-btn');

if (durationFilter) {
    durationFilter.addEventListener('change', (e) => {
        if (e.target.value === 'custom') {
            customDateFilters.classList.remove('hidden');
        } else {
            customDateFilters.classList.add('hidden');
        }
        renderAnalytics();
    });
}

if (chartStartDate) chartStartDate.addEventListener('change', renderAnalytics);
if (chartEndDate) chartEndDate.addEventListener('change', renderAnalytics);
if (categoryFilter) categoryFilter.addEventListener('change', renderAnalytics);
if (typeFilter) typeFilter.addEventListener('change', renderAnalytics);

if (resetAnalyticsFiltersBtn) {
    resetAnalyticsFiltersBtn.addEventListener('click', () => {
        if (durationFilter) durationFilter.value = '30';
        if (customDateFilters) customDateFilters.classList.add('hidden');
        if (chartStartDate) chartStartDate.value = '';
        if (chartEndDate) chartEndDate.value = '';
        if (categoryFilter) categoryFilter.value = 'all';
        if (typeFilter) typeFilter.value = 'all';
        renderAnalytics();
    });
}

// Date helper to parse text dates like "YYYY-MM-DD HH:MM"
function parseTransactionDate(dateStr) {
    if (!dateStr) return new Date();
    // Replace space with T to form ISO format for standard parser
    const cleanStr = dateStr.replace(' ', 'T');
    return new Date(cleanStr);
}

// Generate analytics metrics and render charts
function renderAnalytics() {
    if (!currentUser || !activeTransactions || activeTransactions.length === 0) {
        return;
    }

    const durationVal = durationFilter ? durationFilter.value : '30';
    const categoryVal = categoryFilter ? categoryFilter.value : 'all';
    const typeVal = typeFilter ? typeFilter.value : 'all';

    const now = new Date();
    let startDate = null;
    let endDate = null;

    if (durationVal !== 'all' && durationVal !== 'custom') {
        const days = parseInt(durationVal, 10);
        startDate = new Date();
        startDate.setDate(now.getDate() - days);
    } else if (durationVal === 'custom') {
        const startVal = chartStartDate ? chartStartDate.value : '';
        const endVal = chartEndDate ? chartEndDate.value : '';
        if (startVal) {
            startDate = new Date(startVal);
            startDate.setHours(0, 0, 0, 0);
        }
        if (endVal) {
            endDate = new Date(endVal);
            endDate.setHours(23, 59, 59, 999);
        }
    }

    // 1. Filter transactions
    const filteredTxs = activeTransactions.filter(tx => {
        // Date check
        const txDate = parseTransactionDate(tx.date);
        if (startDate && txDate < startDate) return false;
        if (endDate && txDate > endDate) return false;

        // Category check
        if (categoryVal !== 'all' && tx.category !== categoryVal) return false;

        // Type check
        if (typeVal !== 'all' && tx.type !== typeVal) return false;

        return true;
    });

    // 2. Compute metrics
    let totalIncome = 0;
    let totalSpending = 0;

    filteredTxs.forEach(tx => {
        if (tx.type.toLowerCase() === 'credit') {
            totalIncome += tx.amount;
        } else if (tx.type.toLowerCase() === 'debit') {
            totalSpending += tx.amount;
        }
    });

    const netSavings = totalIncome - totalSpending;
    const txCount = filteredTxs.length;

    // Update metrics UI
    const totalIncomeEl = document.getElementById('metric-total-income');
    const totalExpenseEl = document.getElementById('metric-total-expense');
    const netSavingsEl = document.getElementById('metric-net-savings');
    const txCountEl = document.getElementById('metric-tx-count');

    if (totalIncomeEl) totalIncomeEl.textContent = `₹${totalIncome.toFixed(2)}`;
    if (totalExpenseEl) totalExpenseEl.textContent = `₹${totalSpending.toFixed(2)}`;

    if (netSavingsEl) {
        netSavingsEl.textContent = `₹${netSavings.toFixed(2)}`;
        if (netSavings >= 0) {
            netSavingsEl.className = 'metric-value credit';
        } else {
            netSavingsEl.className = 'metric-value debit';
        }
    }
    if (txCountEl) txCountEl.textContent = txCount;

    // 3. Render charts
    renderSpendingTrendChart(filteredTxs);
    renderSpendingCategoryChart(filteredTxs);
    renderIncomeExpenseComparisonChart(filteredTxs);
}

// Chart 1: Spending Trend over Time (Line Chart)
function renderSpendingTrendChart(transactions) {
    const canvas = document.getElementById('spending-trend-chart');
    if (!canvas) return;

    if (spendingTrendChart) {
        spendingTrendChart.destroy();
    }

    // Filter to Debits (Spendings) and sort by date chronologically
    const debits = transactions
        .filter(tx => tx.type.toLowerCase() === 'debit')
        .map(tx => ({
            dateStr: tx.date.substring(0, 10),
            amount: tx.amount
        }))
        .sort((a, b) => a.dateStr.localeCompare(b.dateStr));

    if (debits.length === 0) {
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = '#64748b';
        ctx.font = '14px Inter';
        ctx.textAlign = 'center';
        ctx.fillText('No spending data for the selected filters', canvas.width / 2, canvas.height / 2);
        return;
    }

    // Aggregate by date (daily total spending) and then compute cumulative spending
    const dailySpendingMap = {};
    debits.forEach(d => {
        dailySpendingMap[d.dateStr] = (dailySpendingMap[d.dateStr] || 0) + d.amount;
    });

    const uniqueDates = Object.keys(dailySpendingMap).sort();
    let cumulativeSum = 0;
    const cumulativeData = uniqueDates.map(date => {
        cumulativeSum += dailySpendingMap[date];
        return cumulativeSum;
    });

    const ctx = canvas.getContext('2d');

    // Create gradient
    const gradient = ctx.createLinearGradient(0, 0, 0, 300);
    gradient.addColorStop(0, 'rgba(2, 132, 199, 0.3)');
    gradient.addColorStop(1, 'rgba(2, 132, 199, 0.0)');

    spendingTrendChart = new Chart(canvas, {
        type: 'line',
        data: {
            labels: uniqueDates,
            datasets: [{
                label: 'Cumulative Spending (₹)',
                data: cumulativeData,
                borderColor: '#0284c7',
                borderWidth: 3,
                backgroundColor: gradient,
                fill: true,
                tension: 0.35,
                pointBackgroundColor: '#0284c7',
                pointBorderColor: '#ffffff',
                pointHoverRadius: 7,
                pointRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            return `Total Spent: ₹${context.raw.toFixed(2)}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: {
                        display: false
                    },
                    ticks: {
                        font: { family: 'Inter', size: 10 },
                        color: '#64748b'
                    }
                },
                y: {
                    grid: {
                        color: '#f1f5f9'
                    },
                    ticks: {
                        font: { family: 'Inter', size: 10 },
                        color: '#64748b',
                        callback: function (value) {
                            return '₹' + value;
                        }
                    }
                }
            }
        }
    });
}

// Chart 2: Spending by Category (Doughnut Chart)
function renderSpendingCategoryChart(transactions) {
    const canvas = document.getElementById('spending-category-chart');
    if (!canvas) return;

    if (spendingCategoryChart) {
        spendingCategoryChart.destroy();
    }

    // Filter to Debits (Spendings) and group by category
    const debits = transactions.filter(tx => tx.type.toLowerCase() === 'debit');

    const categoryMap = {};
    debits.forEach(tx => {
        const cat = tx.category || 'Other';
        categoryMap[cat] = (categoryMap[cat] || 0) + tx.amount;
    });

    const categories = Object.keys(categoryMap);
    const amounts = Object.values(categoryMap);

    if (categories.length === 0) {
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = '#64748b';
        ctx.font = '14px Inter';
        ctx.textAlign = 'center';
        ctx.fillText('No spending data for the selected filters', canvas.width / 2, canvas.height / 2);
        return;
    }

    // Color palette
    const colors = [
        '#0284c7', // cyan
        '#4f46e5', // indigo
        '#a855f7', // purple
        '#f59e0b', // amber
        '#e11d48', // rose
        '#0d9488', // teal
        '#2563eb', // blue
        '#64748b'  // slate
    ];

    spendingCategoryChart = new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: categories,
            datasets: [{
                data: amounts,
                backgroundColor: colors.slice(0, categories.length),
                borderWidth: 2,
                borderColor: '#ffffff',
                hoverOffset: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'right',
                    labels: {
                        font: { family: 'Inter', size: 11, weight: '600' },
                        color: '#475569',
                        padding: 12
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function (context) {
                            const total = context.dataset.data.reduce((a, b) => a + b, 0);
                            const val = context.raw;
                            const percentage = ((val / total) * 100).toFixed(1);
                            return ` ${context.label}: ₹${val.toFixed(2)} (${percentage}%)`;
                        }
                    }
                }
            },
            cutout: '65%'
        }
    });
}

// Chart 3: Income vs Expenses Comparison (Grouped Bar Chart)
function renderIncomeExpenseComparisonChart(transactions) {
    const canvas = document.getElementById('income-expense-chart');
    if (!canvas) return;

    if (incomeExpenseChart) {
        incomeExpenseChart.destroy();
    }

    // Group credits and debits by date
    const dailyData = {}; // { "YYYY-MM-DD": { credit: 0, debit: 0 } }

    transactions.forEach(tx => {
        const dateStr = tx.date.substring(0, 10);
        if (!dailyData[dateStr]) {
            dailyData[dateStr] = { credit: 0, debit: 0 };
        }
        if (tx.type.toLowerCase() === 'credit') {
            dailyData[dateStr].credit += tx.amount;
        } else if (tx.type.toLowerCase() === 'debit') {
            dailyData[dateStr].debit += tx.amount;
        }
    });

    const dates = Object.keys(dailyData).sort();
    const credits = dates.map(d => dailyData[d].credit);
    const debits = dates.map(d => dailyData[d].debit);

    if (dates.length === 0) {
        const ctx = canvas.getContext('2d');
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = '#64748b';
        ctx.font = '14px Inter';
        ctx.textAlign = 'center';
        ctx.fillText('No data available for comparison', canvas.width / 2, canvas.height / 2);
        return;
    }

    incomeExpenseChart = new Chart(canvas, {
        type: 'bar',
        data: {
            labels: dates,
            datasets: [
                {
                    label: 'Income (₹)',
                    data: credits,
                    backgroundColor: '#16a34a',
                    borderRadius: 4
                },
                {
                    label: 'Expenses (₹)',
                    data: debits,
                    backgroundColor: '#dc2626',
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        font: { family: 'Inter', size: 11, weight: '600' },
                        color: '#475569'
                    }
                }
            },
            scales: {
                x: {
                    grid: {
                        display: false
                    },
                    ticks: {
                        font: { family: 'Inter', size: 10 },
                        color: '#64748b'
                    }
                },
                y: {
                    grid: {
                        color: '#f1f5f9'
                    },
                    ticks: {
                        font: { family: 'Inter', size: 10 },
                        color: '#64748b',
                        callback: function (value) {
                            return '₹' + value;
                        }
                    }
                }
            }
        }
    });
}

// ==========================================
// Face Recognition Feature Implementation
// ==========================================

const MIN_CAPTURE_BRIGHTNESS = 60;
const DARK_FRAME_MESSAGE = 'Too dark. Please turn on a light and face it.';

function getCanvasMeanBrightness(canvas) {
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    if (!w || !h) return 0;
    const data = ctx.getImageData(0, 0, w, h).data;
    const totalPixels = w * h;
    const step = Math.max(1, Math.floor(totalPixels / 4096));
    let sum = 0;
    let count = 0;
    for (let p = 0; p < totalPixels; p += step) {
        const idx = p * 4;
        sum += 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
        count++;
    }
    return count > 0 ? sum / count : 0;
}

// 1. Helper function to capture base64 JPEG from video/canvas
function getBase64Image(video, canvas) {
    const width = (video && video.videoWidth > 0) ? video.videoWidth : 640;
    const height = (video && video.videoHeight > 0) ? video.videoHeight : 480;
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    // Draw current video frame onto canvas
    ctx.drawImage(video, 0, 0, width, height);
    // Return base64 representation of the image
    const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
    return dataUrl.split(',')[1]; // Return only the raw base64 string
}

// Reusable burst frame capture returning base64 JPEG frames at 640x480 quality 0.92 + dark check
async function captureFaceFrames(videoEl, canvasEl, count = 3, gapMs = 200, shouldAbort = null) {
    const frames = [];
    let darkCount = 0;
    for (let i = 0; i < count; i++) {
        if (typeof shouldAbort === 'function' && shouldAbort()) {
            return { aborted: true, frames: [], isTooDark: false };
        }
        const frameBase64 = getBase64Image(videoEl, canvasEl);
        if (getCanvasMeanBrightness(canvasEl) < MIN_CAPTURE_BRIGHTNESS) {
            darkCount++;
        }
        frames.push(frameBase64);
        if (i < count - 1) {
            await new Promise((r) => setTimeout(r, gapMs));
        }
    }
    if (typeof shouldAbort === 'function' && shouldAbort()) {
        return { aborted: true, frames: [], isTooDark: false };
    }
    return {
        aborted: false,
        frames,
        isTooDark: darkCount > frames.length / 2
    };
}

// 2. Registration Webcam Controller
faceRegisterCameraToggleBtn.addEventListener('click', async () => {
    if (faceRegisterStream) {
        // Stop the camera
        stopRegisterCamera();
    } else {
        // Start the camera
        try {
            faceRegisterStream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
            });
            faceRegisterVideo.srcObject = faceRegisterStream;
            faceRegisterCameraContainer.style.display = 'block';
            faceRegisterCaptureBtn.classList.remove('hidden');
            faceRegisterCameraToggleBtn.innerHTML = '<i class="fa-solid fa-video-slash"></i> Stop Camera';
            faceRegisterStatus.textContent = 'Camera active. Center your face and capture.';
            faceRegisterStatus.className = 'face-enrollment-badge';
        } catch (err) {
            console.error("Webcam access error:", err);
            faceRegisterStatus.textContent = 'Failed to access camera. Check permissions.';
            faceRegisterStatus.className = 'face-enrollment-badge error';
        }
    }
});

function stopRegisterCamera() {
    if (faceRegisterStream) {
        faceRegisterStream.getTracks().forEach(track => track.stop());
        faceRegisterStream = null;
    }
    faceRegisterVideo.srcObject = null;
    faceRegisterCameraContainer.style.display = 'none';
    faceRegisterCaptureBtn.classList.add('hidden');
    faceRegisterCameraToggleBtn.innerHTML = '<i class="fa-solid fa-video"></i> Start Camera';
}

faceRegisterCaptureBtn.addEventListener('click', () => {
    try {
        const frameBase64 = getBase64Image(faceRegisterVideo, faceRegisterCanvas);
        if (getCanvasMeanBrightness(faceRegisterCanvas) < MIN_CAPTURE_BRIGHTNESS) {
            capturedFaceBase64 = null;
            faceRegisterStatus.textContent = DARK_FRAME_MESSAGE;
            faceRegisterStatus.className = 'face-enrollment-badge error';
            return;
        }
        capturedFaceBase64 = frameBase64;
        faceRegisterStatus.textContent = 'Face scan captured successfully!';
        faceRegisterStatus.className = 'face-enrollment-badge success';
        stopRegisterCamera();
    } catch (err) {
        console.error("Face capture error:", err);
        faceRegisterStatus.textContent = 'Failed to capture face frame.';
        faceRegisterStatus.className = 'face-enrollment-badge error';
    }
});

// 3. Login Webcam Controller (Silent 3-frame capture)
let faceLoginAutoTimeout = null;
let faceLoginCaptureCancelled = false;

async function startFaceLoginCamera() {
    faceLoginCaptureCancelled = false;
    try {
        faceLoginStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
        });
        if (faceLoginCaptureCancelled) {
            stopLoginCamera();
            return;
        }
        faceLoginVideo.srcObject = faceLoginStream;
        faceLoginCameraContainer.style.display = 'block';
        faceLoginCameraToggleBtn.innerHTML = '<i class="fa-solid fa-camera-slash"></i>';
        faceLoginCameraToggleBtn.parentElement.classList.add('scanning');

        faceLoginStatus.textContent = 'Camera active. Hold still...';
        faceLoginStatus.className = 'face-login-status processing';

        faceLoginAutoTimeout = setTimeout(async () => {
            if (faceLoginCaptureCancelled || !faceLoginStream) return;
            await triggerAutoFaceLogin();
        }, 1000);

    } catch (err) {
        console.error("Webcam access error:", err);
        faceLoginStatus.textContent = 'Failed to access camera.';
        faceLoginStatus.className = 'face-login-status error';
    }
}

if (rememberedNotYouBtn) {
    rememberedNotYouBtn.addEventListener('click', () => {
        clearRememberedUser();
        const voiceUserInput = document.getElementById('voice-login-username');
        if (voiceUserInput) voiceUserInput.value = '';
        if (faceLoginUsername) faceLoginUsername.value = '';
        faceLoginStatus.className = 'face-login-status';
        faceLoginStatus.textContent = 'Or start camera to begin face login';
        syncRememberedUserUI();
    });
}

if (faceLoginUsername) {
    faceLoginUsername.addEventListener('input', () => {
        pendingSpokenUsernameConfirm = false;
        if (faceUsernameConfirm) faceUsernameConfirm.classList.add('hidden');
    });
}

if (faceUsernameMicBtn) {
    faceUsernameMicBtn.addEventListener('click', () => {
        if (!recognition) return;
        if (isFaceUsernameRecording) {
            recognition.stop();
        } else {
            window.speechSynthesis.cancel();
            activeSpeechMode = 'face_username';
            isFaceUsernameRecording = true;
            faceUsernameMicBtn.classList.add('listening');
            faceLoginStatus.className = 'face-login-status';
            faceLoginStatus.textContent = "Listening for username...";
            recognition.lang = 'en-IN';
            recognition.start();
        }
    });
}

if (faceUsernameYesBtn) {
    faceUsernameYesBtn.addEventListener('click', async () => {
        pendingSpokenUsernameConfirm = false;
        if (faceUsernameConfirm) faceUsernameConfirm.classList.add('hidden');
        if (!faceLoginStream) {
            await startFaceLoginCamera();
        }
    });
}

if (faceUsernameNotYouBtn) {
    faceUsernameNotYouBtn.addEventListener('click', () => {
        pendingSpokenUsernameConfirm = false;
        if (faceUsernameConfirm) faceUsernameConfirm.classList.add('hidden');
        if (faceLoginUsername) faceLoginUsername.value = '';
        faceLoginStatus.className = 'face-login-status';
        faceLoginStatus.textContent = 'Please type or say your username.';
    });
}

// 3. Login Webcam Controller
faceLoginCameraToggleBtn.addEventListener('click', async () => {
    if (faceLoginStream) {
        stopLoginCamera();
    } else {
        const targetUsername = getTargetFaceUsername();
        if (!targetUsername) {
            faceLoginStatus.textContent = 'Please type or say your username first.';
            faceLoginStatus.className = 'face-login-status error';
            return;
        }
        if (pendingSpokenUsernameConfirm) {
            faceLoginStatus.textContent = 'Please confirm your username or type it first.';
            faceLoginStatus.className = 'face-login-status error';
            return;
        }
        await startFaceLoginCamera();
    }
});

function stopLoginCamera() {
    faceLoginCaptureCancelled = true;
    if (faceLoginAutoTimeout) {
        clearTimeout(faceLoginAutoTimeout);
        faceLoginAutoTimeout = null;
    }
    if (faceLoginStream) {
        faceLoginStream.getTracks().forEach(track => track.stop());
        faceLoginStream = null;
    }
    faceLoginVideo.srcObject = null;
    faceLoginCameraContainer.style.display = 'none';
    faceLoginCaptureBtn.classList.add('hidden');
    faceLoginCameraToggleBtn.innerHTML = '<i class="fa-solid fa-camera"></i>';
    faceLoginCameraToggleBtn.parentElement.classList.remove('scanning');
}

async function triggerAutoFaceLogin() {
    const targetUsername = getTargetFaceUsername();
    if (!targetUsername) {
        faceLoginStatus.textContent = 'Please type or say your username first.';
        faceLoginStatus.className = 'face-login-status error';
        stopLoginCamera();
        return;
    }

    faceLoginStatus.textContent = 'Analyzing face patterns... Please hold still...';
    faceLoginStatus.className = 'face-login-status processing';

    try {
        const captureResult = await captureFaceFrames(
            faceLoginVideo,
            faceLoginCanvas,
            3,
            200,
            () => faceLoginCaptureCancelled || !faceLoginStream
        );
        if (captureResult.aborted) return;
        if (captureResult.isTooDark) {
            faceLoginStatus.textContent = DARK_FRAME_MESSAGE;
            faceLoginStatus.className = 'face-login-status error';
            stopLoginCamera();
            return;
        }

        const response = await fetch('/api/face-login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                username: targetUsername,
                frames: captureResult.frames
            })
        });

        if (!response.ok) {
            let err = {};
            try { err = await response.json(); } catch (_) {}
            if (response.status === 401) {
                faceLoginStatus.textContent = err.detail || 'Face not recognised. Try again or use another login method.';
            } else if (response.status === 423) {
                faceLoginStatus.textContent = err.detail || 'Face login is temporarily locked.';
            } else if (response.status === 503) {
                faceLoginStatus.textContent = 'Face login is unavailable right now. Please use password or voice login.';
            } else {
                faceLoginStatus.textContent = err.detail || 'Face verification failed.';
            }
            faceLoginStatus.className = 'face-login-status error';
            stopLoginCamera();
            return;
        }

        const data = await response.json();
        if (data.success) {
            faceLoginStatus.textContent = 'Authentication successful!';
            faceLoginStatus.className = 'face-login-status success';
            stopLoginCamera();
            if (data.token) {
                sessionStorage.setItem('accessToken', data.token);
            }

            // Login user to the dashboard
            loginUser(data.username, data.name);
        } else {
            faceLoginStatus.textContent = data.message || 'Face match failed.';
            faceLoginStatus.className = 'face-login-status error';
            stopLoginCamera();
        }
    } catch (err) {
        console.error("Face login error:", err);
        faceLoginStatus.textContent = 'Server communication error during face login.';
        faceLoginStatus.className = 'face-login-status error';
        stopLoginCamera();
    }
}

// --- Reset Face Scan Section ---
const resetFaceModal = document.getElementById('reset-face-modal');
const closeFaceModalBtn = document.getElementById('close-face-modal');
const cancelFaceResetBtn = document.getElementById('cancel-face-reset-btn');
const dropdownResetFaceBtn = document.getElementById('dropdown-reset-face-btn');
const resetFaceForm = document.getElementById('reset-face-form');

const resetFaceUsernameInput = document.getElementById('reset-face-username');
const resetFaceQuestionText = document.getElementById('reset-face-question-text');
const resetFaceAnswerInput = document.getElementById('reset-face-answer');
const resetFaceStatus = document.getElementById('reset-face-status');
const resetFaceCameraContainer = document.getElementById('reset-face-camera-container');
const resetFaceVideo = document.getElementById('reset-face-video');
const resetFaceCanvas = document.getElementById('reset-face-canvas');
const resetFaceCameraToggleBtn = document.getElementById('reset-face-camera-toggle-btn');
const resetFaceCaptureBtn = document.getElementById('reset-face-capture-btn');

let resetFaceStream = null;
let capturedResetFaceBase64 = null;

const showResetFaceModal = () => {
    if (resetFaceModal) {
        resetFaceModal.classList.remove('hidden');
    }
    if (resetFaceForm) {
        resetFaceForm.reset();
    }
    if (resetFaceStatus) {
        resetFaceStatus.textContent = 'No face scanned yet';
        resetFaceStatus.className = 'face-enrollment-badge';
    }
    capturedResetFaceBase64 = null;

    if (currentUser) {
        if (resetFaceUsernameInput) resetFaceUsernameInput.value = currentUser.username;
        // Fetch security question
        fetchFaceResetSecurityQuestion(currentUser.username);
    }
};

const hideResetFaceModal = () => {
    if (resetFaceModal) {
        resetFaceModal.classList.add('hidden');
    }
    stopResetFaceCamera();
};

if (dropdownResetFaceBtn) dropdownResetFaceBtn.addEventListener('click', () => {
    showResetFaceModal();
    // Dismiss settings dropdown
    if (settingsDropdown) settingsDropdown.classList.add('hidden');
});

if (closeFaceModalBtn) closeFaceModalBtn.addEventListener('click', hideResetFaceModal);
if (cancelFaceResetBtn) cancelFaceResetBtn.addEventListener('click', hideResetFaceModal);

if (resetFaceModal) {
    resetFaceModal.addEventListener('click', (e) => {
        if (e.target === resetFaceModal) {
            hideResetFaceModal();
        }
    });
}

async function fetchFaceResetSecurityQuestion(username) {
    try {
        const response = await fetch(`/api/forgot-password/get-question?username=${encodeURIComponent(username)}`);
        if (!response.ok) {
            const err = await response.json();
            alert(err.detail || "Failed to fetch security question.");
            return;
        }

        const data = await response.json();
        if (data.success) {
            if (resetFaceQuestionText) resetFaceQuestionText.textContent = data.question;
        }
    } catch (err) {
        console.error(err);
        alert("Error connecting to server.");
    }
}

// Reset Face Webcam Controller
if (resetFaceCameraToggleBtn) {
    resetFaceCameraToggleBtn.addEventListener('click', async () => {
        if (resetFaceStream) {
            stopResetFaceCamera();
        } else {
            try {
                resetFaceStream = await navigator.mediaDevices.getUserMedia({
                    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
                });
                resetFaceVideo.srcObject = resetFaceStream;
                resetFaceCameraContainer.style.display = 'block';
                resetFaceCaptureBtn.classList.remove('hidden');
                resetFaceCameraToggleBtn.innerHTML = '<i class="fa-solid fa-video-slash"></i> Stop Camera';
                resetFaceStatus.textContent = 'Camera active. Center your face and capture.';
                resetFaceStatus.className = 'face-enrollment-badge';
            } catch (err) {
                console.error("Webcam access error:", err);
                resetFaceStatus.textContent = 'Failed to access camera. Check permissions.';
                resetFaceStatus.className = 'face-enrollment-badge error';
            }
        }
    });
}

function stopResetFaceCamera() {
    if (resetFaceStream) {
        resetFaceStream.getTracks().forEach(track => track.stop());
        resetFaceStream = null;
    }
    if (resetFaceVideo) resetFaceVideo.srcObject = null;
    if (resetFaceCameraContainer) resetFaceCameraContainer.style.display = 'none';
    if (resetFaceCaptureBtn) resetFaceCaptureBtn.classList.add('hidden');
    if (resetFaceCameraToggleBtn) resetFaceCameraToggleBtn.innerHTML = '<i class="fa-solid fa-video"></i> Start Camera';
}

if (resetFaceCaptureBtn) {
    resetFaceCaptureBtn.addEventListener('click', () => {
        try {
            const frameBase64 = getBase64Image(resetFaceVideo, resetFaceCanvas);
            if (getCanvasMeanBrightness(resetFaceCanvas) < MIN_CAPTURE_BRIGHTNESS) {
                capturedResetFaceBase64 = null;
                resetFaceStatus.textContent = DARK_FRAME_MESSAGE;
                resetFaceStatus.className = 'face-enrollment-badge error';
                return;
            }
            capturedResetFaceBase64 = frameBase64;
            resetFaceStatus.textContent = 'Face scan captured successfully!';
            resetFaceStatus.className = 'face-enrollment-badge success';
            stopResetFaceCamera();
        } catch (err) {
            console.error("Face capture error:", err);
            resetFaceStatus.textContent = 'Failed to capture face frame.';
            resetFaceStatus.className = 'face-enrollment-badge error';
        }
    });
}

if (resetFaceForm) {
    resetFaceForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const submitBtn = resetFaceForm.querySelector('button[type="submit"]');
        if (submitBtn && submitBtn.disabled) return;

        const username = resetFaceUsernameInput ? resetFaceUsernameInput.value.trim() : '';
        const answer = resetFaceAnswerInput ? resetFaceAnswerInput.value.trim() : '';
        const mpinEl = document.getElementById('reset-face-mpin');
        const mpin = mpinEl ? mpinEl.value : '';

        if (!username || !answer || !mpin) {
            alert("All fields are required.");
            return;
        }

        if (!capturedResetFaceBase64) {
            alert("Please capture a face scan first.");
            return;
        }

        const originalSubmitHTML = submitBtn ? submitBtn.innerHTML : '';
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.textContent = 'Saving face scan...';
        }

        try {
            const response = await fetchWithAuth('/api/settings/reset-face', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    username: username,
                    security_answer: answer,
                    mpin: mpin,
                    face_image_base64: capturedResetFaceBase64
                })
            });

            if (!response.ok) {
                const err = await response.json();
                alert(err.detail || "Failed to update face scan.");
                return;
            }

            const data = await response.json();
            if (data.success) {
                alert("Face scan updated successfully!");
                if (resetFaceAnswerInput) resetFaceAnswerInput.value = '';
                if (mpinEl) mpinEl.value = '';
                hideResetFaceModal();
            }
        } catch (err) {
            console.error(err);
            alert("Error updating face scan.");
        } finally {
            if (submitBtn) {
                submitBtn.disabled = false;
                submitBtn.innerHTML = originalSubmitHTML;
            }
        }
    });
}

// --- Shared Payment Face Approval Modal (Chat & Quick Transfer) ---
const paymentFaceModal = document.getElementById('payment-face-modal');
const closePaymentFaceModalBtn = document.getElementById('close-payment-face-modal');
const paymentModalAmountHero = document.getElementById('payment-modal-amount-hero');
const paymentModalSummary = document.getElementById('payment-modal-summary');
const paymentModalReason = document.getElementById('payment-modal-reason');
const paymentFaceCameraContainer = document.getElementById('payment-face-camera-container');
const paymentFaceVideo = document.getElementById('payment-face-video');
const paymentFaceCanvas = document.getElementById('payment-face-canvas');
const paymentFaceStatus = document.getElementById('payment-face-status');
const paymentFaceMpinGroup = document.getElementById('payment-face-mpin-group');
const paymentFaceMpinInput = document.getElementById('payment-face-mpin-input');
const paymentFaceMpinFallbackBtn = document.getElementById('payment-face-mpin-fallback-btn');
const paymentFaceCancelBtn = document.getElementById('payment-face-cancel-btn');
const paymentFaceTryAgainBtn = document.getElementById('payment-face-try-again-btn');
const paymentFaceApproveBtn = document.getElementById('payment-face-approve-btn');

const QUICK_TRANSFER_COUNTDOWN_SECONDS = 3;
const VOICE_PAYMENT_CONFIRM_TIMEOUT_SECONDS = 15;
const CONFIRM_ARM_DELAY_MS = 700;

let paymentModalState = null;
let paymentModalStream = null;
let paymentModalCountdownTimer = null;
let paymentModalConfirmTimeoutTimer = null;
let paymentModalArmTimer = null;
let paymentModalCameraReady = false;
let paymentModalPromptFinished = true;
let paymentModalCaptureCancelled = false;
let paymentModalInFlight = false;
let paymentModalConfirmed = false;
let paymentModalConfirmArmed = false;
let currentSpokenCueNormalized = '';
let modalRecognitionRestartTimer = null;

const _MODAL_STOP_EN_RE = /\b(cancel|abort|stop|no|nope|wrong|galat|not|nahin|nahi|nako|ruko|thamba|thamb)\b/i;
const _MODAL_STOP_INDIC_WORDS = [
    'रद्द', 'नहीं', 'नही', 'मत', 'नको', 'नाही', 'गलत', 'रुको', 'थांबा', 'थांब', 'कैंसल', 'कॅन्सल'
];
const _MODAL_CONFIRM_PHRASE_RE = /\b(?:ji\s+haan|theek\s+hai(?:\s+bhejo)?|thik\s+hai(?:\s+bhejo)?|haan\s+kar\s*do|haan\s+bhejo|kar\s+do|bhej\s+do|ho\s+kara)\b/i;
const _MODAL_CONFIRM_WORD_RE = /\b(yes|yeah|yep|confirm|confirmed|ok|okay|haan|ha|han|ho|hoy|chalel|kardo|bhejdo|pathva|pathwa)\b/i;
const _MODAL_CONFIRM_INDIC_PHRASES = [
    'जी हां', 'जी हाँ', 'ठीक है', 'ठीक है भेजो',
    'हां कर दो', 'हाँ कर दो', 'हां करदो', 'हाँ करदो',
    'कर दो', 'भेज दो', 'हां भेजो', 'हाँ भेजो', 'हो करा'
];
const _MODAL_CONFIRM_INDIC_WORDS = [
    'हां', 'हाँ', 'हो', 'होय', 'चालेल', 'कन्फर्म', 'ओके', 'यस',
    'करदो', 'भेजदो', 'पाठवा'
];

function matchesAppSpokenText(transcript) {
    if (!currentSpokenCueNormalized) return false;
    const ttsActive = ('speechSynthesis' in window && window.speechSynthesis.speaking) || !paymentModalConfirmArmed;
    if (!ttsActive) return false;
    const normAlt = String(transcript || '')
        .toLowerCase()
        .replace(/[.,!?।:;'"()-]+/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
    const normCue = currentSpokenCueNormalized
        .replace(/[.,!?।:;'"()-]+/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
    if (!normAlt || normAlt.length < 6) return false;
    return normCue.includes(normAlt) || normAlt.includes(normCue);
}
const _MODAL_DEVANAGARI_DIGITS_MAP = {
    '०': '0', '१': '1', '२': '2', '३': '3', '४': '4',
    '५': '5', '६': '6', '७': '7', '८': '8', '९': '9'
};
const _MODAL_WORD_NUMBERS = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
    'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
    'eleven': 11, 'twelve': 12, 'thirteen': 13, 'fourteen': 14, 'fifteen': 15,
    'sixteen': 16, 'seventeen': 17, 'eighteen': 18, 'nineteen': 19,
    'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50,
    'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90,
    'ek': 1, 'teen': 3, 'char': 4, 'panch': 5, 'paanch': 5, 'saat': 7, 'aath': 8, 'nau': 9, 'das': 10,
    'bees': 20, 'tees': 30, 'chalis': 40, 'pachas': 50, 'pannas': 50,
    'एक': 1, 'दो': 2, 'दोन': 2, 'तीन': 3, 'चार': 4, 'पांच': 5, 'पाच': 5,
    'छह': 6, 'सहा': 6, 'सात': 7, 'आठ': 8, 'नौ': 9, 'नऊ': 9, 'दस': 10, 'दहा': 10
};
const _MODAL_WORD_SCALES = {
    'hundred': 100, 'sau': 100, 'सौ': 100, 'शंभर': 100,
    'thousand': 1000, 'hazaar': 1000, 'hajar': 1000, 'हजार': 1000, 'हज़ार': 1000,
    'lakh': 100000, 'lac': 100000, 'लाख': 100000
};

function debugSpeechLog(...args) {
    try {
        if (localStorage.getItem('debugPerf') === '1') {
            console.log('[speech]', ...args);
        }
    } catch (_) {}
}

function extractNumbersFromModalTranscript(transcript) {
    const normalized = String(transcript || '')
        .replace(/[०-९]/g, ch => _MODAL_DEVANAGARI_DIGITS_MAP[ch] || ch)
        .replace(/(?<=\d),(?=\d)/g, '')
        .toLowerCase()
        .trim();
    const tokens = normalized.replace(/[,!?।:;()"']+/g, ' ').split(/\s+/).filter(Boolean);
    const nums = [];
    let active = false;
    let total = 0;
    let current = 0;
    const flush = () => {
        if (active) nums.push(total + current);
        active = false;
        total = 0;
        current = 0;
    };
    for (const rawTok of tokens) {
        const tok = rawTok.replace(/\.+$/, '');
        if (/^\d+(?:\.\d+)?$/.test(tok)) {
            flush();
            active = true;
            current = Number(tok);
            continue;
        }
        if (tok in _MODAL_WORD_NUMBERS) {
            if (!active) active = true;
            current += _MODAL_WORD_NUMBERS[tok];
            continue;
        }
        if (tok in _MODAL_WORD_SCALES) {
            const scale = _MODAL_WORD_SCALES[tok];
            if (!active) { active = true; current = 1; }
            if (scale === 100) {
                current = (current || 1) * 100;
            } else {
                total += (current || 1) * scale;
                current = 0;
            }
            continue;
        }
        if (tok === 'and' && active) continue;
        flush();
    }
    flush();
    return nums;
}

function isModalStopTranscript(transcript, modalAmount) {
    if (!transcript) return false;
    const lowered = transcript.toLowerCase().trim();
    if (_MODAL_STOP_EN_RE.test(lowered)) return true;
    const tokens = lowered.split(/[\s,।!?.]+/);
    if (tokens.some(tok => _MODAL_STOP_INDIC_WORDS.includes(tok))) return true;
    const spokenNums = extractNumbersFromModalTranscript(transcript);
    const expected = Number(modalAmount);
    if (spokenNums.length > 0 && Number.isFinite(expected)) {
        if (spokenNums.some(n => Math.abs(n - expected) > 1e-6)) {
            return true;
        }
    }
    return false;
}

function isModalConfirmTranscript(transcript) {
    if (!transcript) return false;
    const lowered = String(transcript).toLowerCase().trim();
    if (_MODAL_CONFIRM_PHRASE_RE.test(lowered)) return true;
    if (_MODAL_CONFIRM_WORD_RE.test(lowered)) return true;
    if (_MODAL_CONFIRM_INDIC_PHRASES.some(p => lowered.includes(p))) return true;
    const tokens = lowered.split(/[\s,।!?.]+/).filter(Boolean);
    return tokens.some(tok => _MODAL_CONFIRM_INDIC_WORDS.includes(tok));
}

function clearPaymentModalConfirmTimeout() {
    if (paymentModalConfirmTimeoutTimer) {
        clearTimeout(paymentModalConfirmTimeoutTimer);
        paymentModalConfirmTimeoutTimer = null;
    }
}

function clearPaymentModalArmTimer() {
    if (paymentModalArmTimer) {
        clearTimeout(paymentModalArmTimer);
        paymentModalArmTimer = null;
    }
}

function updatePaymentModalWaitingStatus() {
    if (!paymentModalState || !paymentModalCameraReady || paymentModalInFlight || paymentModalState.mode !== 'chat') {
        return;
    }
    if (paymentFaceStatus) {
        if (paymentModalState.required === 'face+mpin') {
            paymentFaceStatus.textContent = getPaymentText('pm-enter-mpin-first');
            paymentFaceStatus.className = paymentModalConfirmArmed ? 'face-login-status processing' : 'face-login-status';
        } else {
            const hint = getPaymentText('pm-say-yes-status');
            paymentFaceStatus.textContent = paymentModalConfirmArmed
                ? `${getPaymentText('pm-listening-prefix')} ${hint}`
                : hint;
            paymentFaceStatus.className = paymentModalConfirmArmed ? 'face-login-status processing' : 'face-login-status';
        }
    }
}

function armPaymentConfirmation() {
    clearPaymentModalArmTimer();
    if (!paymentModalState || paymentModalState.mode !== 'chat' || paymentModalInFlight) {
        return;
    }
    if ('speechSynthesis' in window && window.speechSynthesis.speaking) {
        paymentModalArmTimer = setTimeout(armPaymentConfirmation, 150);
        return;
    }
    paymentModalConfirmArmed = true;
    currentSpokenCueNormalized = '';
    updatePaymentModalWaitingStatus();
    if (!paymentModalConfirmed) {
        startPaymentModalConfirmTimeout();
    }
}

function scheduleArmPaymentConfirmation() {
    clearPaymentModalArmTimer();
    paymentModalConfirmArmed = false;
    updatePaymentModalWaitingStatus();
    if (!paymentModalState || paymentModalState.mode !== 'chat' || paymentModalInFlight) {
        return;
    }
    paymentModalArmTimer = setTimeout(() => {
        paymentModalArmTimer = null;
        armPaymentConfirmation();
    }, CONFIRM_ARM_DELAY_MS);
}

function startPaymentModalConfirmTimeout() {
    clearPaymentModalConfirmTimeout();
    if (!paymentModalState || paymentModalState.mode !== 'chat' || paymentModalInFlight || paymentModalConfirmed) {
        return;
    }
    const targetPendingId = paymentModalState.pendingId;
    paymentModalConfirmTimeoutTimer = setTimeout(() => {
        paymentModalConfirmTimeoutTimer = null;
        if (
            paymentModalState &&
            paymentModalState.mode === 'chat' &&
            paymentModalState.pendingId === targetPendingId &&
            !paymentModalInFlight &&
            !paymentModalConfirmed
        ) {
            handlePaymentModalCancel({ timeout: true });
        }
    }, VOICE_PAYMENT_CONFIRM_TIMEOUT_SECONDS * 1000);
}

function clearModalRecognitionRestartTimer() {
    if (modalRecognitionRestartTimer) {
        clearTimeout(modalRecognitionRestartTimer);
        modalRecognitionRestartTimer = null;
    }
}

function scheduleModalRecognitionRestart(delayMs = 150) {
    clearModalRecognitionRestartTimer();
    modalRecognitionRestartTimer = setTimeout(() => {
        modalRecognitionRestartTimer = null;
        if (paymentModalState && !paymentModalInFlight) {
            startModalCancelRecognition();
        }
    }, delayMs);
}

function startModalCancelRecognition(retryCount = 0) {
    if (typeof recognition === 'undefined' || !recognition) return;
    if (!paymentModalState || paymentModalInFlight) return;
    clearModalRecognitionRestartTimer();
    activeSpeechMode = 'payment_cancel';
    try {
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.maxAlternatives = 3;
        recognition.lang = selectedLanguage;
        recognition.start();
        debugSpeechLog('modal listening started (continuous, interim, maxAlt=3)');
    } catch (err) {
        debugSpeechLog('modal recognition.start error', err && err.name, retryCount);
        if (err && err.name === 'InvalidStateError' && retryCount === 0) {
            try { recognition.abort(); } catch (_) {}
            setTimeout(() => {
                if (paymentModalState && !paymentModalInFlight) {
                    startModalCancelRecognition(1);
                }
            }, 120);
        }
    }
}

function stopModalCancelRecognition() {
    clearModalRecognitionRestartTimer();
    if (activeSpeechMode === 'payment_cancel') {
        activeSpeechMode = 'assistant';
        if (typeof recognition !== 'undefined' && recognition) {
            recognition.continuous = false;
            recognition.interimResults = false;
            recognition.maxAlternatives = 1;
            try { recognition.abort(); } catch (_) {}
        }
    }
}

function formatPaymentAmountDisplay(amount) {
    const num = Number(amount);
    if (!Number.isFinite(num)) return String(amount);
    if (Number.isInteger(num)) {
        return num.toLocaleString('en-IN');
    }
    return num.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function setPaymentActionButtonsDisabled(disabled) {
    if (paymentFaceApproveBtn) paymentFaceApproveBtn.disabled = disabled;
    if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.disabled = disabled;
    if (paymentSubmitBtn) {
        paymentSubmitBtn.disabled = disabled || Boolean(paymentModalState && paymentModalState.mode === 'quick_transfer');
    }
}

function clearPaymentModalCountdown() {
    if (paymentModalCountdownTimer) {
        clearInterval(paymentModalCountdownTimer);
        paymentModalCountdownTimer = null;
    }
}

function stopPaymentModalCamera(markCancelled = true) {
    clearPaymentModalCountdown();
    paymentModalCameraReady = false;
    if (markCancelled) {
        paymentModalCaptureCancelled = true;
    }
    if (paymentModalStream) {
        paymentModalStream.getTracks().forEach(track => track.stop());
        paymentModalStream = null;
    }
    if (paymentFaceVideo) paymentFaceVideo.srcObject = null;
    if (paymentFaceCameraContainer) paymentFaceCameraContainer.style.display = 'none';
}

function closePaymentFaceModal() {
    clearPaymentModalArmTimer();
    clearPaymentModalConfirmTimeout();
    stopModalCancelRecognition();
    stopPaymentModalCamera(true);
    if (paymentFaceMpinInput) paymentFaceMpinInput.value = '';
    if (paymentFaceMpinGroup) paymentFaceMpinGroup.classList.add('hidden');
    if (paymentModalAmountHero) {
        paymentModalAmountHero.textContent = '';
        paymentModalAmountHero.classList.add('hidden');
    }
    if (paymentModalReason) {
        paymentModalReason.textContent = '';
        paymentModalReason.classList.add('hidden');
    }
    if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.classList.add('hidden');
    if (paymentFaceStatus) {
        paymentFaceStatus.textContent = '';
        paymentFaceStatus.className = 'face-login-status';
    }
    paymentModalState = null;
    paymentModalInFlight = false;
    paymentModalConfirmed = false;
    paymentModalConfirmArmed = false;
    paymentModalPromptFinished = true;
    setPaymentActionButtonsDisabled(false);
    if (paymentFaceModal) paymentFaceModal.classList.add('hidden');
}

function confirmAndCaptureChatPayment() {
    if (!paymentModalState || paymentModalInFlight) return;
    paymentModalConfirmed = true;
    paymentModalPromptFinished = true;
    clearPaymentModalArmTimer();
    clearPaymentModalConfirmTimeout();
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }
    if (paymentModalCameraReady && paymentModalStream) {
        captureAndSubmitPaymentModal({ confirmed: true });
    } else if (paymentFaceStatus) {
        paymentFaceStatus.textContent = getPaymentText('pm-hold-still');
        paymentFaceStatus.className = 'face-login-status processing';
    }
}

function startPaymentModalCountdown() {
    if (!paymentModalState || paymentModalState.mode !== 'quick_transfer') {
        return;
    }
    if (!paymentModalCameraReady || !paymentModalPromptFinished || paymentModalInFlight) {
        return;
    }
    clearPaymentModalCountdown();

    if (paymentModalAmountHero) {
        paymentModalAmountHero.textContent = `Rs ${formatPaymentAmountDisplay(paymentModalState.amount)} -> ${paymentModalState.recipientName}`;
        paymentModalAmountHero.classList.remove('hidden');
    }

    let secondsLeft = QUICK_TRANSFER_COUNTDOWN_SECONDS;
    const renderTick = () => {
        if (!paymentModalState || paymentModalCaptureCancelled || paymentModalInFlight) {
            clearPaymentModalCountdown();
            return;
        }
        if (paymentFaceStatus) {
            paymentFaceStatus.textContent = getPaymentText('pm-countdown', {
                amount: formatPaymentAmountDisplay(paymentModalState.amount),
                recipient: paymentModalState.recipientName,
                seconds: secondsLeft
            });
            paymentFaceStatus.className = 'face-login-status processing';
        }
    };

    renderTick();
    paymentModalCountdownTimer = setInterval(() => {
        if (!paymentModalState || paymentModalCaptureCancelled || paymentModalInFlight) {
            clearPaymentModalCountdown();
            return;
        }
        secondsLeft -= 1;
        if (secondsLeft <= 0) {
            clearPaymentModalCountdown();
            captureAndSubmitPaymentModal();
        } else {
            renderTick();
        }
    }, 1000);
}

function maybeBeginCountdownOrPromptMpin() {
    if (!paymentModalState || !paymentModalCameraReady || paymentModalInFlight) {
        return;
    }
    if (paymentModalState.mode === 'chat') {
        if (paymentModalConfirmed) {
            captureAndSubmitPaymentModal({ confirmed: true });
            return;
        }
        updatePaymentModalWaitingStatus();
        if (paymentModalState.required === 'face+mpin' && paymentFaceMpinInput) {
            paymentFaceMpinInput.focus();
        }
        return;
    }
    if (!paymentModalPromptFinished) {
        return;
    }
    if (paymentModalState.required === 'face+mpin') {
        const currentMpin = paymentFaceMpinInput ? paymentFaceMpinInput.value.trim() : '';
        if (/^\d{4}$/.test(currentMpin)) {
            startPaymentModalCountdown();
        } else {
            if (paymentFaceStatus) {
                paymentFaceStatus.textContent = getPaymentText('pm-enter-mpin-first');
                paymentFaceStatus.className = 'face-login-status';
            }
            if (paymentFaceMpinInput) paymentFaceMpinInput.focus();
        }
    } else {
        startPaymentModalCountdown();
    }
}

function onPaymentPromptSpoken() {
    if (!paymentModalState) return;
    paymentModalPromptFinished = true;
    startModalCancelRecognition();
    if (paymentModalState.mode === 'chat') {
        if (paymentModalCameraReady) {
            maybeBeginCountdownOrPromptMpin();
        }
        if (!paymentModalConfirmed) {
            scheduleArmPaymentConfirmation();
        }
    } else {
        maybeBeginCountdownOrPromptMpin();
    }
}

function triggerPaymentMpinFallback(noticeText = '') {
    const mode = paymentModalState ? paymentModalState.mode : null;
    closePaymentFaceModal();
    const msg = noticeText || getPaymentText('pm-mpin-fallback-notice');

    if (mode === 'chat') {
        if (mpinInputWrapper) mpinInputWrapper.classList.remove('hidden');
        if (typeMpinInput) {
            typeMpinInput.value = '';
            typeMpinInput.focus();
        }
        appendAssistantChatMessage(msg);
        speakText(msg);
    } else if (mode === 'quick_transfer') {
        setQuickTransferMpinFallback(true, msg);
    }
}

async function startPaymentModalCamera() {
    if (!paymentModalState || !paymentFaceModal) return;
    stopPaymentModalCamera(false);
    paymentModalCaptureCancelled = false;
    paymentModalCameraReady = false;
    if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.classList.add('hidden');

    if (paymentFaceStatus) {
        paymentFaceStatus.textContent = getPaymentText('pm-starting-camera');
        paymentFaceStatus.className = 'face-login-status processing';
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        triggerPaymentMpinFallback(getPaymentText('pm-camera-unavailable'));
        return;
    }

    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
        });
        if (paymentModalCaptureCancelled || !paymentModalState) {
            stream.getTracks().forEach(track => track.stop());
            return;
        }
        paymentModalStream = stream;
        if (paymentFaceVideo) paymentFaceVideo.srcObject = paymentModalStream;
        if (paymentFaceCameraContainer) paymentFaceCameraContainer.style.display = 'block';
        paymentModalCameraReady = true;

        if (!paymentModalPromptFinished && paymentModalState.required === 'face+mpin') {
            if (paymentFaceStatus) {
                paymentFaceStatus.textContent = getPaymentText('pm-enter-mpin-first');
                paymentFaceStatus.className = 'face-login-status';
            }
            if (paymentFaceMpinInput) paymentFaceMpinInput.focus();
        } else {
            maybeBeginCountdownOrPromptMpin();
        }
    } catch (_) {
        triggerPaymentMpinFallback(getPaymentText('pm-camera-unavailable'));
    }
}

async function captureAndSubmitPaymentModal(options = {}) {
    if (paymentModalInFlight || !paymentModalState) return;
    clearPaymentModalCountdown();
    clearPaymentModalConfirmTimeout();

    const isConfirmed = Boolean(
        (options && options.confirmed) || paymentModalConfirmed || paymentModalState.mode !== 'chat'
    );
    if (paymentModalState.mode === 'chat' && !isConfirmed) {
        startPaymentModalConfirmTimeout();
        return;
    }

    if (paymentModalState.required === 'face+mpin') {
        const mpinVal = paymentFaceMpinInput ? paymentFaceMpinInput.value.trim() : '';
        if (!/^\d{4}$/.test(mpinVal)) {
            if (paymentFaceStatus) {
                paymentFaceStatus.textContent = getPaymentText('pm-invalid-mpin');
                paymentFaceStatus.className = 'face-login-status error';
            }
            if (paymentFaceMpinInput) paymentFaceMpinInput.focus();
            if (paymentModalState.mode === 'chat') {
                paymentModalConfirmed = false;
                startPaymentModalConfirmTimeout();
            }
            return;
        }
    }

    if (!paymentModalStream) {
        paymentModalPromptFinished = true;
        if (paymentModalState.mode === 'chat' && isConfirmed) {
            paymentModalConfirmed = true;
        }
        await startPaymentModalCamera();
        return;
    }

    paymentModalInFlight = true;
    stopModalCancelRecognition();
    setPaymentActionButtonsDisabled(true);

    if (paymentFaceStatus) {
        paymentFaceStatus.textContent = getPaymentText('pm-hold-still');
        paymentFaceStatus.className = 'face-login-status processing';
    }

    let requestState = paymentModalState;
    let shouldRestartAfterFailure = false;
    try {
        const captureResult = await captureFaceFrames(
            paymentFaceVideo,
            paymentFaceCanvas,
            3,
            200,
            () => paymentModalCaptureCancelled || !paymentModalStream
        );
        stopPaymentModalCamera(false);

        if (captureResult.aborted || !paymentModalState) {
            return;
        }
        if (captureResult.isTooDark) {
            if (paymentFaceStatus) {
                paymentFaceStatus.textContent = getPaymentText('pm-dark');
                paymentFaceStatus.className = 'face-login-status error';
            }
            if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.classList.remove('hidden');
            shouldRestartAfterFailure = true;
            return;
        }

        if (paymentFaceStatus) {
            paymentFaceStatus.textContent = getPaymentText('pm-submitting');
            paymentFaceStatus.className = 'face-login-status processing';
        }

        let endpoint = '';
        let payload = {};
        if (requestState.mode === 'chat') {
            endpoint = '/api/transfers/approve-face';
            payload = {
                pending_id: requestState.pendingId,
                frames: captureResult.frames,
                confirmed: true
            };
        } else {
            endpoint = '/api/payments/transfer';
            payload = {
                username: currentUser ? currentUser.username : '',
                recipient_username: requestState.recipientUsername,
                amount: requestState.amount,
                source_account: requestState.sourceAccount,
                frames: captureResult.frames
            };
        }

        if (requestState.required === 'face+mpin' && paymentFaceMpinInput) {
            payload.mpin = paymentFaceMpinInput.value.trim();
        }

        const response = await fetchWithAuth(endpoint, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!paymentModalState) return;

        if (!response.ok) {
            let err = {};
            try { err = await response.json(); } catch (_) {}

            if (response.status === 403 || response.status === 401) {
                if (paymentFaceStatus) {
                    paymentFaceStatus.textContent = err.detail || 'Face verification failed.';
                    paymentFaceStatus.className = 'face-login-status error';
                }
                if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.classList.remove('hidden');
                shouldRestartAfterFailure = true;
                return;
            }
            if (response.status === 409) {
                triggerPaymentMpinFallback(err.detail || getPaymentText('pm-mpin-fallback-notice'));
                return;
            }
            if (response.status === 410) {
                const expiredMsg = err.detail || getPaymentText('pm-expired');
                const mode = requestState.mode;
                closePaymentFaceModal();
                if (mpinInputWrapper) mpinInputWrapper.classList.add('hidden');
                if (typeMpinInput) typeMpinInput.value = '';
                if (mode === 'chat') {
                    appendAssistantChatMessage(expiredMsg);
                    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
                    speakText(expiredMsg);
                } else {
                    alert(expiredMsg);
                }
                return;
            }
            if (response.status === 423) {
                const lockedMsg = err.detail || 'Temporarily locked.';
                const mode = requestState.mode;
                closePaymentFaceModal();
                if (mode === 'chat') {
                    appendAssistantChatMessage(lockedMsg);
                    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
                    speakText(lockedMsg);
                } else {
                    alert(lockedMsg);
                }
                return;
            }
            if (response.status === 429) {
                if (paymentFaceStatus) {
                    paymentFaceStatus.textContent = err.detail || 'Too many attempts. Please wait a few minutes and try again.';
                    paymentFaceStatus.className = 'face-login-status error';
                }
                if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.classList.add('hidden');
                return;
            }
            if (response.status === 503) {
                triggerPaymentMpinFallback(getPaymentText('pm-service-unavailable'));
                return;
            }

            if (paymentFaceStatus) {
                paymentFaceStatus.textContent = err.detail || 'Face verification failed.';
                paymentFaceStatus.className = 'face-login-status error';
            }
            if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.classList.remove('hidden');
            shouldRestartAfterFailure = true;
            return;
        }

        const data = await response.json();
        const mode = requestState.mode;
        const formattedAmt = formatPaymentAmountDisplay(requestState.amount);
        const recName = requestState.recipientName || '';
        const screenSentText = getPaymentText('pm-screen-sent', {
            amount: formattedAmt,
            recipient: recName
        });
        const doneVoiceText = isReadPaymentDetailsAloudEnabled()
            ? getPaymentText('pm-done-summary', { amount: formattedAmt, recipient: recName })
            : getPaymentText('pm-cue-done-private');
        closePaymentFaceModal();

        if ('speechSynthesis' in window) {
            window.speechSynthesis.cancel();
        }

        if (mode === 'chat') {
            appendAssistantChatMessage(`${screenSentText} ${data.response || ''}`.trim(), data.active_agent);
            const tPerf = performance.now();
            updateDashboard(data.state);
            logPerfMetric('recent_transactions_refresh', performance.now() - tPerf);
            speakText(doneVoiceText);
            if (mpinInputWrapper) mpinInputWrapper.classList.add('hidden');
            if (typeMpinInput) typeMpinInput.value = '';
        } else {
            alert(screenSentText || data.message || "Payment completed successfully!");
            speakText(doneVoiceText);
            const amtInput = document.getElementById('payment-amount');
            const recInput = document.getElementById('payment-recipient');
            if (amtInput) amtInput.value = '';
            if (recInput) recInput.value = '';
            setQuickTransferMpinFallback(false);
            if (currentUser) fetchInitialState(currentUser.username, 'recent_transactions_refresh');
        }
    } catch (err) {
        if (err && err.message === 'Unauthorized') {
            closePaymentFaceModal();
            return;
        }
        if (paymentFaceStatus) {
            paymentFaceStatus.textContent = 'Server communication error. Please try again or use MPIN.';
            paymentFaceStatus.className = 'face-login-status error';
        }
        if (paymentFaceTryAgainBtn) paymentFaceTryAgainBtn.classList.remove('hidden');
        shouldRestartAfterFailure = true;
    } finally {
        paymentModalInFlight = false;
        setPaymentActionButtonsDisabled(false);
        if (shouldRestartAfterFailure && paymentModalState) {
            if (paymentModalState.mode === 'chat') {
                paymentModalConfirmed = false;
                scheduleArmPaymentConfirmation();
            }
            startModalCancelRecognition();
        }
    }
}

async function openPaymentFaceModal(config) {
    if (!paymentFaceModal) return;
    closePaymentFaceModal();

    paymentModalState = {
        mode: config.mode,
        pendingId: config.pendingId || null,
        recipientUsername: config.recipientUsername || null,
        recipientName: config.recipientName || '',
        sourceAccount: config.sourceAccount || 'savings',
        amount: config.amount,
        required: config.required || 'face',
        reason: config.reason || null,
        rollingTotal: config.rollingTotal ?? 0,
        faceOnlyMax: config.faceOnlyMax ?? 5000,
        faceOnlyCap: config.faceOnlyCap ?? 10000
    };
    paymentModalPromptFinished = !config.deferCountdown;

    if (paymentModalAmountHero) {
        paymentModalAmountHero.textContent = `Rs ${formatPaymentAmountDisplay(paymentModalState.amount)} -> ${paymentModalState.recipientName}`;
        paymentModalAmountHero.classList.remove('hidden');
    }

    if (paymentModalSummary) {
        paymentModalSummary.textContent = getPaymentText('pm-summary', {
            amount: formatPaymentAmountDisplay(paymentModalState.amount),
            recipient: paymentModalState.recipientName
        });
    }

    if (paymentModalReason) {
        if (paymentModalState.required === 'face+mpin' && paymentModalState.reason === 'over_per_tx') {
            paymentModalReason.textContent = getPaymentText('pm-reason-over-per-tx', {
                face_only_max: formatPaymentAmountDisplay(paymentModalState.faceOnlyMax)
            });
            paymentModalReason.classList.remove('hidden');
        } else if (paymentModalState.required === 'face+mpin' && paymentModalState.reason === 'over_rolling_cap') {
            paymentModalReason.textContent = getPaymentText('pm-reason-over-rolling-cap', {
                rolling_total: formatPaymentAmountDisplay(paymentModalState.rollingTotal),
                face_only_cap: formatPaymentAmountDisplay(paymentModalState.faceOnlyCap)
            });
            paymentModalReason.classList.remove('hidden');
        } else {
            paymentModalReason.textContent = '';
            paymentModalReason.classList.add('hidden');
        }
    }

    if (paymentFaceMpinGroup && paymentFaceMpinInput) {
        paymentFaceMpinInput.value = '';
        if (paymentModalState.required === 'face+mpin') {
            paymentFaceMpinGroup.classList.remove('hidden');
        } else {
            paymentFaceMpinGroup.classList.add('hidden');
        }
    }

    if (paymentSubmitBtn && paymentModalState.mode === 'quick_transfer') {
        paymentSubmitBtn.disabled = true;
    }

    if (!config.deferCountdown && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }

    paymentFaceModal.classList.remove('hidden');
    startModalCancelRecognition();
    if (paymentModalState.mode === 'chat' && !config.deferCountdown) {
        scheduleArmPaymentConfirmation();
    }
    await startPaymentModalCamera();
}

if (paymentFaceMpinInput) {
    paymentFaceMpinInput.addEventListener('input', () => {
        if (!paymentModalState || paymentModalState.required !== 'face+mpin') return;
        if (paymentModalInFlight) return;
        if (/^\d{4}$/.test(paymentFaceMpinInput.value.trim())) {
            if (paymentModalState.mode === 'chat') {
                confirmAndCaptureChatPayment();
            } else {
                maybeBeginCountdownOrPromptMpin();
            }
        } else {
            clearPaymentModalCountdown();
            if (paymentModalState.mode === 'chat') {
                paymentModalConfirmed = false;
            }
            if (paymentFaceStatus && paymentModalCameraReady) {
                paymentFaceStatus.textContent = getPaymentText('pm-enter-mpin-first');
                paymentFaceStatus.className = 'face-login-status';
            }
        }
    });
}

if (paymentFaceApproveBtn) {
    paymentFaceApproveBtn.addEventListener('click', async () => {
        if (!paymentModalState || paymentModalInFlight) return;
        if (paymentModalState.mode === 'chat') {
            confirmAndCaptureChatPayment();
        } else {
            paymentModalPromptFinished = true;
            await captureAndSubmitPaymentModal({ confirmed: true });
        }
    });
}

if (paymentFaceTryAgainBtn) {
    paymentFaceTryAgainBtn.addEventListener('click', async () => {
        if (paymentModalInFlight || !paymentModalState) return;
        paymentModalPromptFinished = true;
        if (paymentModalState.mode === 'chat') {
            paymentModalConfirmed = false;
            scheduleArmPaymentConfirmation();
        }
        await startPaymentModalCamera();
    });
}

if (paymentFaceMpinFallbackBtn) {
    paymentFaceMpinFallbackBtn.addEventListener('click', () => {
        triggerPaymentMpinFallback(getPaymentText('pm-mpin-fallback-notice'));
    });
}

async function handlePaymentModalCancel(options = {}) {
    const spokenStop = Boolean(options && options.spokenStop);
    const timedOut = Boolean(options && options.timeout);
    const mode = paymentModalState ? paymentModalState.mode : null;
    const pendingId = paymentModalState ? paymentModalState.pendingId : null;
    closePaymentFaceModal();

    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel();
    }

    const spokenKey = timedOut
        ? 'pm-no-confirmation'
        : 'pm-cue-cancelled-private';

    if (mode === 'chat') {
        if (mpinInputWrapper) mpinInputWrapper.classList.add('hidden');
        if (typeMpinInput) typeMpinInput.value = '';
        if (pendingId) {
            try {
                const resp = await fetchWithAuth('/api/transfers/cancel', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ pending_id: pendingId })
                });
                if (resp.status === 404) {
                    return;
                }
                if (resp.ok) {
                    const data = await resp.json();
                    const screenMsg = timedOut
                        ? getPaymentText('pm-no-confirmation')
                        : (spokenStop ? getPaymentText('pm-cue-cancelled-private') : (data.response || getPaymentText('pm-cue-cancelled-private')));
                    appendAssistantChatMessage(screenMsg);
                    if (data.state) updateDashboard(data.state);
                    speakText(getPaymentText(spokenKey));
                    return;
                }
            } catch (_) {}
        }
    }
    if (spokenStop || timedOut) {
        speakText(getPaymentText(spokenKey));
    }
}

if (paymentFaceCancelBtn) {
    paymentFaceCancelBtn.addEventListener('click', handlePaymentModalCancel);
}

if (closePaymentFaceModalBtn) {
    closePaymentFaceModalBtn.addEventListener('click', handlePaymentModalCancel);
}



