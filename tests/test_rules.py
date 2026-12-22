def test_rule_settings_persist_and_alert(tmp_path):
    from test_occupancy_and_alerts import _make_coord
    from vault_monitor.events.rule_engine import RuleEngine
    c=_make_coord(tmp_path); r=RuleEngine(c.db,c.alert_manager)
    r.save({"maximum_occupancy":1})
    assert c.db.get_setting("rule_settings")["maximum_occupancy"]==1
    r.evaluate({"people_currently_inside":2},run_id=3)
    assert any("Maximum occupancy" in a.title for a in c.db.list_alerts(run_id=3))
