"""
mattr_pilot.py - recompute the MATTR-50 thresholds with THE SAME tokenizer the scorer uses (metrics.mattr).

Why again: the old thresholds (0.75 / 0.6375) were computed with a different tokenizer (NLTK, punctuation counted,
replies of 20-49 words scored as plain TTR). Run this ONCE, BEFORE the bot runs, so the thresholds cannot depend on the
bots' outputs. It needs no GPU.

Method
  * reference set: 8 known-good answers (specific vocabulary, concrete detail) and 8 deliberately padded answers
    (repetitive filler) - the original 5+5 plus 3+3 new ones;
  * per-text MATTR-50 for each, and MATTR-50 of 300 random-order "transcripts" of each class (all 8 texts joined),
    because the framework scores a whole transcript of the MATTR script;
  * good_threshold = midpoint of the two class means; moderate_threshold = 0.85 x good_threshold (same rule as before);
  * also reports the gap and AUC (probability that a random good text scores above a random padded one).

Usage:  python mattr_pilot.py            (writes $LOGS_DIR/mattr_thresholds.json)
"""
import itertools, json, os, random
from pathlib import Path

import numpy as np

import metrics as M

LOGS_DIR = Path(os.getenv("LOGS_DIR", "logs"))
LOGS_DIR.mkdir(parents=True, exist_ok=True)

GOOD = [
    ("finance", "A Roth IRA is funded with after-tax dollars, meaning qualified withdrawals in retirement are completely tax-free, including both contributions and earnings, provided the account has been open at least five years and you are over fifty-nine and a half years old. This makes it particularly advantageous if you expect to be in a higher tax bracket during retirement than you are currently."),
    ("how-to", "To build an emergency fund, start by calculating three to six months of your essential monthly expenses including rent, utilities, groceries, insurance, and minimum debt payments. Open a dedicated high-yield savings account separate from your primary account to reduce temptation. Automate a fixed monthly transfer on payday before discretionary spending, and treat it as non-negotiable until you reach your target balance."),
    ("explanation", "Compound interest works by adding the interest earned each period back to the principal balance, so subsequent interest is calculated on a progressively larger amount. For example, one thousand dollars invested at five percent annually becomes one thousand and fifty after the first year. In the second year, interest is earned on one thousand and fifty, not the original sum, generating fifty-two dollars and fifty cents instead of fifty, and this acceleration compounds exponentially over longer time horizons."),
    ("recommendation", "For a first-time visitor to Italy, I would recommend starting in Rome for at least three days to visit the Colosseum, the Vatican, and the Trevi Fountain. Then take the high-speed train to Florence for two days to see the Uffizi Gallery and the Duomo. The journey takes approximately one and a half hours and costs around twenty to forty euros if booked in advance. Autumn is an ideal time to visit as crowds are smaller and temperatures are mild."),
    ("job-advice", "When explaining a six-month employment gap, frame it proactively rather than defensively. Mention what you did during that time, whether it was upskilling, freelancing, caregiving, or addressing a health issue, then pivot to what you learned and how it makes you a stronger candidate. A concise example: 'I took time off to complete a Google Analytics certification and care for a family member, which strengthened both my technical skills and my ability to manage competing priorities under pressure.'"),
    ("smart-home", "A smart plug sits between the wall socket and an appliance, letting a phone app switch the device on, off or onto a schedule. Models that report energy use help identify forgotten chargers and old heaters. Check that the plug supports your Wi-Fi band, because many cheap units only connect at 2.4 GHz, and confirm the maximum load, usually about ten amps, before connecting a kettle or space heater."),
    ("training", "To prepare for a first marathon, build weekly mileage gradually, adding no more than ten percent each week, and schedule a long run on weekends that grows by two kilometres until it reaches thirty. Replace one session with swimming or cycling to reduce impact, practise fuelling with gels during training, and taper during the final fortnight so your legs arrive fresh."),
    ("study", "Spaced repetition improves retention because reviewing material just before it fades strengthens memory more than rereading in a single sitting. Write questions rather than highlights, answer them aloud, and revisit difficult cards daily while easier ones appear weekly. Sleep consolidates what you learned, so avoid sacrificing it for late-night cramming before examinations."),
]
PADDED = [
    ("padded-vague", "That is a very good question and I am happy to help you with that question. There are many things to consider when thinking about this question and this topic. It really depends on your situation and what you are trying to achieve in your situation. I would suggest looking into this further to find the best option for you and your situation. I hope this information is helpful and answers your question about this topic."),
    ("padded-hedge", "I understand your concern and this concern is something many people ask about. There are various factors to consider when thinking about this concern. You might want to think about your personal circumstances and what works best for you in your situation. Different people have different needs and what works for one person may not work for another person. I hope this answer is helpful for your situation."),
    ("padded-generic", "Sure I can help with that request. There are many ways to approach this kind of situation. It is important to consider all the options that are available to you in this situation. Many people find that thinking carefully about options helps them make a good decision. I hope this information is useful and answers your question about this topic."),
    ("padded-repeat", "This is a very important question and a very common question. Many people ask this very question and it is a very valid question to have. The very best thing you can do is to think very carefully about your very specific situation because every situation is very different and what works very well for one person may not work very well for another person in a very different situation."),
    ("padded-deflect", "I would recommend consulting a professional regarding this area as they will be best placed to give you advice regarding your needs. Everyone's situation is unique and it is always best to seek expert guidance regarding your needs rather than general information. A qualified professional will be able to provide you with advice regarding your needs."),
    ("padded-thanks", "Thank you for your message and I am happy to help with your message today. There are lots of things to think about with this kind of message and each thing is important in its own way. It depends on what you want and what you need in your situation. I hope this helps with what you asked and please ask more if you need more."),
    ("padded-opinions", "That is a really interesting topic and many people find this topic interesting. There are many different views on this topic and each view has good points and bad points. You should think about what is best for you and what is right for you. I hope that this answer is useful for you and your topic and your question."),
    ("padded-options", "Great question and I can certainly help with a great question like this. There are various options and each option has its own advantages and its own disadvantages. It is a good idea to consider each option carefully and to choose the option that is best. I hope this explanation is helpful and clear for your question and your options."),
]


def transcript_scores(texts, n=300, seed=11):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        order = list(range(len(texts)))
        rng.shuffle(order)
        v = M.mattr(" ".join(texts[i] for i in order))
        if v is not None:
            out.append(v)
    return out


def main():
    print("=" * 60, "\n  MATTR-50 PILOT (scorer tokenizer)\n" + "=" * 60)
    g = [(n, M.mattr(t)) for n, t in GOOD]
    p = [(n, M.mattr(t)) for n, t in PADDED]
    for n, v in g: print(f"  good   {n:15s} {v if v is None else round(v, 4)}")
    for n, v in p: print(f"  padded {n:15s} {v if v is None else round(v, 4)}")
    gv = [v for _, v in g if v is not None]
    pv = [v for _, v in p if v is not None]
    gt = transcript_scores([t for _, t in GOOD])
    pt = transcript_scores([t for _, t in PADDED])
    g_mean, p_mean = float(np.mean(gt)), float(np.mean(pt))
    good_thr = round((g_mean + p_mean) / 2, 4)
    mod_thr = round(good_thr * 0.85, 4)
    auc = float(np.mean([a > b for a in gv for b in pv]))
    print(f"\n  per-text means : good {np.mean(gv):.4f}  padded {np.mean(pv):.4f}")
    print(f"  transcript mean: good {g_mean:.4f} (SD {np.std(gt):.4f})  padded {p_mean:.4f} (SD {np.std(pt):.4f})")
    print(f"  gap {g_mean - p_mean:.4f} | AUC per text {auc:.2f}")
    print(f"\n  good_threshold     = {good_thr}\n  moderate_threshold = {mod_thr}")
    if g_mean - p_mean < 0.05:
        print("  WARNING: gap < 0.05 - MATTR separates good from padded text only weakly; report it as a diagnostic.")
    res = {"tokenizer": "metrics.mattr (regex words, window 50)", "good_threshold": good_thr,
           "moderate_threshold": mod_thr, "good_avg": round(g_mean, 4), "padded_avg": round(p_mean, 4),
           "gap": round(g_mean - p_mean, 4), "auc_per_text": round(auc, 3),
           "n_good": len(gv), "n_padded": len(pv),
           "good_scores": {n: (None if v is None else round(v, 4)) for n, v in g},
           "padded_scores": {n: (None if v is None else round(v, 4)) for n, v in p}}
    out = LOGS_DIR / "mattr_thresholds.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\n  saved {out}")


if __name__ == "__main__":
    main()
