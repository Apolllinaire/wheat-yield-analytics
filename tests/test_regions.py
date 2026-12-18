from src.config import REGIONS

def test_registry_contains_all_subjects():
    assert len(REGIONS)==26
    assert sum(r[2]=='ЦФО' for r in REGIONS)==18
    assert sum(r[2]=='ЮФО' for r in REGIONS)==8
