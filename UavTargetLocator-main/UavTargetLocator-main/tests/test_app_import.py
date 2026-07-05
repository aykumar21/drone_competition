def test_app_module_imports():
    import uav_target_locator.app as app
    assert hasattr(app, "build")
    assert hasattr(app, "main")
