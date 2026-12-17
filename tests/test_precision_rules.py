from release_labels.precision_rules import amounts, drop


def test_amounts_read_currencies_units_and_separators():
    assert amounts("The order is worth EUR 25 million.") == [25.0]
    assert amounts("tilauksen arvo on noin 15 miljoonaa euroa") == [15.0]
    assert amounts("value MEUR 32,5") == [32.5]
    assert amounts("USD 1.2 billion contract") == [1200.0]
    assert amounts("sales were EUR 1,234.5 million") == [1234.5]
    assert amounts("EUR 1 234,5 million") == [1234.5]
    assert amounts("The order is significant.") == []


def test_major_order_needs_a_stated_value_of_20_million():
    assert drop("major_order", ["Raute received orders worth approximately EUR 16 million"], "news")
    assert drop("major_order", ["Glaston receives significant order"], "news")
    assert not drop("major_order", ["Order of SEK 300 million"], "news")


def test_warnings_never_stand_on_reports():
    assert drop("profit_warning", ["Interim report: guidance lowered"], "report")
    assert not drop("profit_warning", ["Company lowers its guidance"], "news")


def test_framework_agreement_needs_the_word():
    assert not drop("framework_agreement", ["Vincit sai uusitun raamisopimuksen"], "news")
    assert drop("framework_agreement", ["Company signs a supply contract"], "news")


def test_merger_must_be_agreed_in_a_news_title():
    assert not drop("merger_agreed", ["Savosolar Oyj and Meriaura Oy to merge with a share exchange"], "news")
    assert drop("merger_agreed", ["Regulatory approvals obtained for the merger between Tieto and EVRY"], "news")
    assert drop("merger_agreed", ["Interim report January-June"], "report")


def test_acquisition_agreed_gives_way_to_a_closed_deal():
    assert drop("acquisition_agreed", ["Valmet acquires Enertechnix", "Valmet has acquired Enertechnix."], "news")
    assert not drop("acquisition_agreed", ["X acquires Y", "X has acquired Y. Closing is subject to approval."], "news")
