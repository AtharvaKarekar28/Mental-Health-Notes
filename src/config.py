"""Shared settings. Training (E-DAIC) and the app both read these, so features always line up."""

# Action units that BOTH OpenFace (E-DAIC) and LibreFace (our app) output.
# Intensity (0-5 scale) and presence (0/1). Using the overlap keeps train and demo features comparable.
AU_INTENSITY = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
AU_PRESENCE = [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23]

AU_NAMES = {
    1: "inner brow raise", 2: "outer brow raise", 4: "brow lowerer", 5: "upper lid raise",
    6: "cheek raise", 7: "lid tightener", 9: "nose wrinkle", 10: "upper lip raise",
    12: "lip corner pull (smile)", 14: "dimpler", 15: "lip corner depressor",
    17: "chin raise", 20: "lip stretch", 23: "lip tightener", 24: "lip pressor",
    25: "lips part", 26: "jaw drop",
}

# eGeMAPS low-level descriptors we summarise. Key = our short name, value = substring to find in the column name.
VOICE_LLD = {
    "loudness": "loudness",
    "f0": "f0semitone",
    "jitter": "jitterlocal",
    "shimmer": "shimmerlocaldb",
    "hnr": "hnrdbacf",
    "alpha_ratio": "alpharatio",
    "hammarberg": "hammarberg",
    "spectral_flux": "spectralflux",
}
# Pitch-type features are only meaningful on voiced frames
VOICED_ONLY = {"f0", "jitter", "shimmer", "hnr"}

# Simple linguistic markers that research links to low mood
FIRST_PERSON = {"i", "me", "my", "mine", "myself"}
ABSOLUTIST = {"always", "never", "nothing", "completely", "totally", "entire", "everything",
              "constantly", "definitely", "all", "every", "whole"}

# Face frames below this tracker confidence are dropped
MIN_FACE_CONFIDENCE = 0.8

# PHQ-8 >= 10 is the standard cut-off for moderate+ depressive symptoms
PHQ_CUTOFF = 10

SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
