import json
import threading

import pytest

from planetary_stacker import cli
from planetary_stacker.finish import recipe as recipe_
from planetary_stacker.finish.recipe import Recipe, Store, built_in, built_ins
from planetary_stacker.model import FinishSettings, StackSettings


def test_a_recipe_for_every_object_and_a_general_one():
    for obj in ("jupiter", "saturn", "mars", "venus", "mercury", "uranus", "neptune", "moon", "sun", "sun-halpha"):
        r = built_in(obj)
        assert r.object == obj and r.name and r.note and r.built_in
    assert built_in("moon").stack.surface and built_in("sun").stack.surface and not built_in("jupiter").stack.surface
    assert built_in(None).object is None and built_in("pluto").object is None and built_in("Sun H-alpha").object == "sun-halpha"
    built_in("jupiter").finish.strength = 0.9  # a copy: the program's own stays as it is
    assert built_in("jupiter").finish.strength == 0.0 and len(built_ins()) == 11


def test_a_recipe_comes_back_from_its_file(tmp_path):
    r = Recipe("My C8: Jupiter / good seeing", "jupiter", "C8", "ASI462MC", StackSettings(percent=15.0, enlarge=1.5),
               FinishSettings(strength=0.2, layers=[[2.0, 0.1]] * 6, balance=[1.1, 1.0, 0.9]), "for nights of good seeing")
    store = Store(tmp_path / "recipes")
    assert store.all() == []
    path = store.save(r)
    assert path.parent == tmp_path / "recipes" and path.suffix == ".json" and not list(path.parent.glob("*.part"))
    assert store.all() == [r] and store.get(r.name) == r and Recipe.from_json(r.to_json()) == r
    store.save(Recipe(r.name, "jupiter", "C8", "ASI462MC", finish=FinishSettings(strength=0.5)))
    assert len(store.all()) == 1 and store.get(r.name).finish.strength == 0.5  # the same name: replaced
    (tmp_path / "recipes" / "broken.json").write_text("{not json", encoding="utf-8")
    assert len(store.all()) == 1
    assert store.delete(r.name) and not store.delete(r.name) and store.all() == []


def test_recipes_with_nearly_the_same_name_keep_their_own_files(tmp_path):
    store, names = Store(tmp_path), ["Jupiter 2x/3x", "Jupiter 2x+3x", "Mars", "mars", "★", "☆"]
    for i, name in enumerate(names):
        store.save(Recipe(name, "jupiter", finish=FinishSettings(strength=i / 10)))
    assert {r.name: r.finish.strength for r in store.all()} == {name: i / 10 for i, name in enumerate(names)}
    path = store.save(Recipe("mars", "jupiter", finish=FinishSettings(strength=0.9)))  # the same name: replaced, not added
    assert len(store.all()) == 6 and store.get("mars").finish.strength == 0.9 and store.get("Mars").finish.strength == 0.2
    path.rename(tmp_path / "from a friend.json")  # a recipe's file may have any name
    assert store.delete("mars") and not store.delete("mars") and store.get("Mars") and len(store.all()) == 5


def test_a_recipe_that_is_being_read_can_be_replaced_and_deleted(tmp_path):
    """The window reads them on other threads, and Windows replaces and deletes no file that is open."""
    store = Store(tmp_path)
    path = store.save(Recipe("mine", "jupiter"))

    def held(do):
        with open(path, encoding="utf-8") as f:
            soon = threading.Timer(0.12, f.close)
            soon.start()
            done = do()
            soon.join()
        return done
    held(lambda: store.save(Recipe("mine", "jupiter", finish=FinishSettings(strength=0.3))))
    assert store.get("mine").finish.strength == 0.3 and [p.name for p in tmp_path.iterdir()] == [path.name]
    assert held(lambda: store.delete("mine")) and store.all() == []


def test_a_damaged_recipe_does_not_take_the_others_with_it(tmp_path, caplog):
    store = Store(tmp_path)
    store.save(Recipe("Mine", "jupiter", finish=FinishSettings(saturation=1.9)))
    bad = ["[]", "null", "5", "", "{", '{"name": "x", "version": "3"}', '{"name": "x", "object": 5}', '{"stack": null}',
           '{"finish": "abc"}', '{"finish": {"strength": "a lot"}}', '{"finish": {"layers": [[1, 0]]}}',
           '{"finish": {"balance": [1, "a", 1]}}', '{"version": 9, "finish": {"sun_colour": "blue"}}',
           '{"version": 9, "finish": {"method": "new"}}']
    for i, text in enumerate(bad):
        (tmp_path / f"bad {i}.json").write_text(text, encoding="utf-8")
        with pytest.raises((ValueError, TypeError)):
            recipe_.read(tmp_path / f"bad {i}.json")
    assert [r.name for r in store.all()] == ["Mine"] and store.best("jupiter").name == "Mine"
    assert len([m for m in caplog.messages if "is left out" in m]) == len(bad)  # each is said once
    good = {"version": 9, "name": "Newer", "finish": {"strength": 1, "something_new": [3]}, "stack": {"percent": 20}}
    (tmp_path / "good.json").write_text(json.dumps(good), encoding="utf-8-sig")
    assert store.get("Newer").finish.strength == 1 and store.get("Newer").stack.percent == 20
    for (owner, name), words in cli.WORDS.items():  # the same words as on the command line
        assert owner == "Options" or set(recipe_.WORDS[name]) - {None} == set(words)
    for r in built_ins():
        recipe_._check(r.finish.to_json(), FinishSettings)
        recipe_._check(r.stack.to_json(), StackSettings)


def test_the_best_recipe_for_object_telescope_and_camera(tmp_path):
    store = Store(tmp_path)
    assert store.best("jupiter", "C8", "ASI462MC").built_in  # nothing saved: the program's own
    store.save(Recipe("Jupiter, C8", "jupiter", "C8", "ASI462MC"))
    store.save(Recipe("Jupiter, Newton", "jupiter", "Newton 250", "ASI462MC"))
    store.save(Recipe("Jupiter, any", "jupiter"))
    store.save(Recipe("Moon, C8", "moon", "C8", "ASI462MC"))
    assert store.best("jupiter", "C8", "ASI462MC").name == "Jupiter, C8"
    assert store.best("jupiter", "c8", "other").name == "Jupiter, C8"  # the telescope counts more than the camera
    assert store.best("jupiter", "Newton 250", "ASI462MC").name == "Jupiter, Newton"
    assert store.best("jupiter", "Refractor", "ASI678MC").name == "Jupiter, any"  # rather none named than the wrong one
    assert store.best("jupiter").name == "Jupiter, any"
    assert store.best("moon", "C8", None).name == "Moon, C8"
    assert store.best("saturn", "C8", "ASI462MC").name == "Saturn" and store.best(None).name == "General"
    store.save(Recipe("Unknown, C8", None, "C8", "ASI462MC"))  # an object without a recipe of its own: by the same rule
    assert store.best(None, "C8", "other").name == store.best("pluto", "C8", None).name == "Unknown, C8"
    assert store.best(None, "Newton 250", "ASI678MC").name == store.best("pluto", "Newton 250").name == "General"
