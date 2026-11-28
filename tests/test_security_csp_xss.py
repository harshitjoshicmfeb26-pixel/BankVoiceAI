from main import CONTENT_SECURITY_POLICY


def test_csp_header_present_on_index_and_static_file(client):
    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert index_resp.headers.get("Content-Security-Policy") == CONTENT_SECURITY_POLICY

    js_resp = client.get("/app.js")
    assert js_resp.status_code == 200
    assert js_resp.headers.get("Content-Security-Policy") == CONTENT_SECURITY_POLICY


def test_register_rejects_angle_brackets_in_name_and_username(client):
    bad_name_resp = client.post(
        "/api/register",
        json={
            "username": "cleanuser1",
            "password": "password123",
            "name": "<img src=x onerror=alert(1)>",
            "voice_passphrase": "my voice phrase test",
            "mpin": "1234",
            "security_question": "Pet name?",
            "security_answer": "Rex",
        },
    )
    assert bad_name_resp.status_code == 400
    assert "name" in bad_name_resp.json()["detail"].lower()

    bad_username_resp = client.post(
        "/api/register",
        json={
            "username": "bad<user>",
            "password": "password123",
            "name": "Clean Name",
            "voice_passphrase": "my voice phrase test",
            "mpin": "1234",
            "security_question": "Pet name?",
            "security_answer": "Rex",
        },
    )
    assert bad_username_resp.status_code == 400
    assert "username" in bad_username_resp.json()["detail"].lower()
