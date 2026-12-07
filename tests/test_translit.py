from voices.textstats import script_of
from voices.translit import kazakh_informal_latin, kazakh_russian_keyboard, russian_informal_latin


def test_kazakh_to_informal_latin():
    assert kazakh_informal_latin("Сәлем, қалайсың?") == "Salem, qalaisyng?"


def test_russian_to_informal_latin():
    assert russian_informal_latin("Привет, как дела?") == "Privet, kak dela?"


def test_kazakh_on_russian_keyboard():
    assert kazakh_russian_keyboard("Қазақстан Республикасы") == "Казакстан Республикасы"


def test_script_detection():
    assert script_of("Hello world") == "Latin"
    assert script_of("Сәлем әлем") == "Cyrillic"
    assert script_of("ياخشىمۇسىز") == "Arabic"
    assert script_of(kazakh_informal_latin("Сәлем әлем")) == "Latin"
