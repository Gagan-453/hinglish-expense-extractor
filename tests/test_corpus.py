from hinglish_expense.datamine.corpus import classify, scrub


def test_spend_needs_a_cue_near_the_amount():
    assert classify("kal maine 170 rs ka khana khaya, 30 rs ka GST diya") == "spend"
    assert classify("mera recharge karo yaar 100 rupye ka") == "spend"
    assert classify("120 ki lee hai") == "spend"
    assert classify("aashirwad ke liye shukriya") is None            # 'liye' = for, no amount
    assert classify("rotten tomatoes ne 59% diya") is None             # rating, not money


def test_scrub_removes_handles_and_urls_before_classifying():
    assert scrub("@rahul2015 dekho https://t.co/x9") == "@user dekho <URL>"
    assert classify(scrub("@rahul2015 ke liye")) is None
