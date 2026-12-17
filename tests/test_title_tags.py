"""Release titles get the event tags a reader would give them, in Finnish, Swedish and English."""
import pytest

from release_labels.title_tags import tags


@pytest.mark.parametrize("title, expected", [
    ("Inside information, profit warning: Talenom cuts its guidance for 2023", ["profit_warning"]),
    ("Remedy Entertainment Oyj: Remedy alentaa vuoden 2022 liikevaihto- ja liiketulosnäkymiään", ["profit_warning"]),
    ("Positiivinen tulosvaroitus: PunaMusta Media Oyj nostaa tilikauden 2021 liikevaihtonäkymiään", ["guidance_up"]),
    ("Cargotec specifies upwards its operating profit guidance for 2010", ["guidance_up"]),
    ("Raisio plc: Raisio revising its 2017 outlook", ["guidance_change"]),
    ("Standard & Poor's nosti Metsä Boardin luottoluokitusta ja muutti näkymät positiiviseksi", []),
    ("Osavuosikatsaus Q3: liikevaihto kasvoi, ohjeistus ennallaan", []),
    ("Konecranes Oyj: Toimitusjohtaja Rob Smith jättää Konecranesin", ["ceo_leaving"]),
    ("Wärtsiläs koncernchef Ole Johansson går i pension", ["ceo_leaving"]),
    ("Harri Savolainen nimitetty Fondian toimitusjohtajaksi, kaupallinen johtaja Erkki Hyvärinen jättää yhtiön", ["ceo_appointed"]),
    ("Aspo: Kauko Oy:n toimitusjohtaja eroaa", []),
    ("Carl-Henrik Hammar appointed Managing Director of Ponsse's Swedish subsidiary", []),
    ("Outotec aloittaa YT-neuvottelut - koskee joitakin Suomen ja Saksan yksiköitä", ["layoffs"]),
    ("Outokumpu cuts 200 jobs in Finland after finalised statutory negotiations", ["layoffs"]),
    ("Nokia deploys private LTE to Western Power Distribution for smart grid trials", []),
    ("Kone: KONE wins major order for Qatar's Doha Metro project", ["order"]),
    ("Order intake grew 12% in the third quarter", []),
    ("Inside information: Duell has agreed to acquire UK based Tran-Am Ltd", ["acquisition"]),
    ("Construction begins for Wärtsilä's joint venture company's new production facilities in China", []),
    ("Sievi Capital myy omistuksensa iLOQ:ssa", ["divestment"]),
    ("INSIDE INFORMATION: Duell Corporation is planning a fully guaranteed rights offering of approximately EUR 20 million", ["share_issue"]),
    ("The Board of Directors of Administer has resolved on a share issue to the company itself without consideration", []),
    ("Share issue without payment (split) by Verkkokauppa.com Oyj registered", ["split_or_consolidation"]),
    ("Sievi Capital Oyj:n suunnattu maksuton osakeanti lisäosakeohjelman 2020–2024 toteuttamiseksi", []),
    ("Titanium Oyj on päättänyt suunnatusta maksuttomasta osakeannista", []),
    ("Final result of Inission AB's public tender offer for all Incap Corporation's shares", ["tender_offer"]),
    ("Finnair julkistaa takaisinostotarjouksen tulokset", []),
    ("Kojamo plc: 10 largest shareholders after the completion of the Initial Public Offering", ["share_issue"]),
    ("Componenta hakee yrityssaneerausta", ["distress"]),
    ("Alma Media to join the city of Helsinki's climate covenant", []),
    ("Wärtsilä Corporation: Inside information: Wärtsilä begins a strategic review of its Energy Storage business", ["strategic_review"]),
    ("U.S. FDA accepts New Drug Application for review and grants Priority Review for darolutamide", ["trial_or_approval"]),
    ("Telia Company and Ericsson demonstrate record-breaking speed and latency in live 5G field trial", []),
    ("Arbitration tribunal solved the dispute between Enento Group and Eniro", ["legal"]),
    ("Atria kirjaa arvonalentumistappioita Venäjän liikearvosta", ["writedown"]),
    ("Metsä Board Oyj:n liiketulos ilman kertaluonteisia eriä 180 miljoonaa euroa vuonna 2015", []),
])
def test_titles_get_the_tags_a_reader_would_give(title, expected):
    assert tags(title) == expected
