"""
NeuroDetect – Flask application.

Wires the browser workflow to the real EEG/ML pipeline:
    upload -> validate -> preprocess -> visualize -> extract features
           -> centroid classification (Alzheimer's) / alpha-asymmetry (Depression)
           -> results -> metrics -> PDF report.
"""
import json
import os
import uuid
import csv
import io

from flask import (
    Flask, render_template, request, redirect, url_for, session, flash, jsonify, abort,
    Response,
)
from werkzeug.utils import secure_filename

from config import Config, ensure_dirs
from neuro import (
    db, auth, eeg_io, preprocessing, features, classifier, depression, viz,
    quality, advanced as advanced_analysis, xai,
)
from neuro.constants import (
    FEATURE_LABELS, DISPLAY_FEATURES, FEATURE_DESCRIPTIONS,
)

app = Flask(__name__)
app.config.from_object(Config)

ensure_dirs()
db.init_db(Config.DB_PATH)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _load_metrics():
    if os.path.exists(Config.METRICS_PATH):
        with open(Config.METRICS_PATH) as f:
            return json.load(f)
    return None


def _current_user():
    uid = auth.current_user_id()
    return db.get_user_by_id(Config.DB_PATH, uid) if uid else None


@app.context_processor
def inject_user():
    user = _current_user()
    return {"current_user": user, "logged_in": bool(user)}


def _owned_analysis_or_404(analysis_id):
    a = db.get_analysis(Config.DB_PATH, analysis_id)
    if not a or a["user_id"] != auth.current_user_id():
        abort(404)
    return a


def _owned_patient_or_404(patient_id):
    """Server-side data isolation: a patient is only reachable by its own
    doctor. Any other doctor (or a stranger) gets a 404 — existence is not
    revealed. Every patient-scoped route goes through this."""
    p = db.get_patient(Config.DB_PATH, patient_id)
    if not p or p["doctor_id"] != auth.current_user_id():
        abort(404)
    return p


def _patient_for_analysis(a):
    """Return the owned patient linked to an analysis, else None (legacy/
    unassigned analyses, and never another doctor's patient)."""
    pid = a.get("patient_id")
    if not pid:
        return None
    p = db.get_patient(Config.DB_PATH, pid)
    if p and p["doctor_id"] == auth.current_user_id():
        return p
    return None


def _sanitize_meta(meta):
    """Strip server-only fields (never leak filesystem paths to the client)."""
    # Large visual payloads are returned in dedicated response properties.  The
    # metadata object remains small and never exposes the server path.
    private_or_large = {
        "stored_path", "waveform", "raw_waveform", "comparison_waveform",
        "signal_preview", "quality",
    }
    safe = {k: v for k, v in meta.items() if k not in private_or_large}
    return safe


def _model_ready():
    return os.path.exists(Config.ALZ_MODEL_PATH) and os.path.exists(Config.SCALER_PATH)


def _quality_error_message(report):
    if report.get("missing_channels"):
        return (
            "Required electrode(s) not found: "
            + ", ".join(report["missing_channels"])
            + ". Review the quality report for the mapped montage."
        )
    if report.get("sampling_frequency_hz", 0) <= 90:
        return "Sampling frequency is too low for the existing 0.5–45 Hz preprocessing pipeline."
    return "The recording contains invalid numerical data and cannot be processed safely."


def _ingest_eeg(stored_path, original_name, patient):
    """Run shared upload/sample ingestion and create an analysis record.

    The established preprocessing call is unchanged.  Quality and browser
    previews are observational additions around it and never alter model input.
    Returns ``(payload, status_code)``.
    """
    raw = eeg_io.load_raw(stored_path)
    mapping, missing = eeg_io.find_channels(raw)
    quality_report = quality.assess_raw(raw, mapping, missing)
    try:
        quality_report["chart"] = viz.quality_chart_png(quality_report)
    except Exception:  # a chart must never hide the underlying quality numbers
        app.logger.exception("Quality chart rendering failed")
        quality_report["chart"] = None

    if not quality_report.get("analysis_allowed"):
        return {
            "ok": False,
            "error": _quality_error_message(quality_report),
            "quality": quality_report,
        }, 400

    # Retain the exact validation and preprocessing functions used before the
    # upgrade.  find_channels() above only enables a quality report on failure.
    mapping = eeg_io.map_channels(raw)
    meta = eeg_io.describe(raw, mapping)
    original_uv, original_sfreq = preprocessing.mapped_data_uv(raw, mapping)
    data, sfreq = preprocessing.preprocess(raw, mapping)
    if abs(original_sfreq - sfreq) > 1e-9:
        raise eeg_io.EEGError("Unexpected sampling-frequency change during preprocessing.")

    quality_report["preprocessing_comparison"] = quality.processing_comparison(
        original_uv, data, sfreq,
    )
    wave = viz.waveform_png(
        data, sfreq, title="Preprocessed EEG — existing 0.5–45 Hz pipeline",
    )
    try:
        raw_wave = viz.waveform_png(
            original_uv, sfreq, title="Original EEG — mapped channels (unfiltered)",
        )
        comparison = viz.comparison_waveform_png(original_uv, data, sfreq)
        preview = viz.signal_preview(original_uv, data, sfreq)
    except Exception:
        app.logger.exception("Supplementary EEG visualization failed")
        raw_wave, comparison, preview = None, None, None

    meta.update({
        "stored_path": stored_path,
        "waveform": wave,
        "raw_waveform": raw_wave,
        "comparison_waveform": comparison,
        "signal_preview": preview,
        "quality": quality_report,
        "original_name": original_name,
        "preprocessing": {
            "channel_order": list(mapping.keys()),
            "bandpass_hz": [0.5, 45.0],
            "epoch_seconds": 10.0,
            "artifact_rejection": "Peak-to-peak threshold with a three-epoch floor (existing pipeline)",
        },
    })
    analysis_id = db.create_analysis(
        Config.DB_PATH, auth.current_user_id(), original_name, meta,
        patient_id=patient["id"],
    )
    return {
        "ok": True,
        "analysis_id": analysis_id,
        "filename": original_name,
        "meta": _sanitize_meta(meta),
        "waveform": wave,
        "raw_waveform": raw_wave,
        "comparison_waveform": comparison,
        "signal_preview": preview,
        "quality": quality_report,
        "message": "EEG file uploaded, quality-checked and validated successfully.",
    }, 200


# --------------------------------------------------------------------------- #
# Public pages
# --------------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html", active="home")


@app.route("/about")
def about():
    return render_template("about.html", active="about")


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = (request.form.get("full_name") or "").strip()
        email = (request.form.get("email") or "").strip()
        pw = request.form.get("password") or ""
        pw2 = request.form.get("confirm_password") or ""
        hospital = (request.form.get("hospital") or "").strip()
        phone = (request.form.get("phone") or "").strip()

        errors = []
        if len(full_name) < 2:
            errors.append("Please enter your full name.")
        if not auth.valid_email(email):
            errors.append("Please enter a valid email address.")
        if len(pw) < 6:
            errors.append("Password must be at least 6 characters.")
        if pw != pw2:
            errors.append("Passwords do not match.")
        if not errors and db.get_user_by_email(Config.DB_PATH, email):
            errors.append("An account with this email already exists.")

        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("register.html", active="register",
                                   form={"full_name": full_name, "email": email,
                                         "hospital": hospital, "phone": phone}), 400

        db.create_user(Config.DB_PATH, full_name, email, auth.hash_password(pw),
                       hospital=hospital or None, phone=phone or None, role="doctor")
        flash("Account created successfully. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html", active="register", form={})


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        pw = request.form.get("password") or ""
        user = db.get_user_by_email(Config.DB_PATH, email)
        if not user or not auth.verify_password(user["password_hash"], pw):
            flash("Invalid email or password.", "error")
            return render_template("login.html", active="login",
                                   form={"email": email}), 401

        session.clear()
        session["user_id"] = user["id"]
        session["user_name"] = user["full_name"]
        session["role"] = user.get("role") or "doctor"
        flash(f"Welcome back, {user['full_name']}.", "success")
        nxt = request.args.get("next")
        return redirect(nxt if nxt and nxt.startswith("/") else url_for("dashboard"))

    return render_template("login.html", active="login", form={})


@app.route("/logout", methods=["POST", "GET"])
def logout():
    # Clean up this user's transient uploaded files.
    uid = auth.current_user_id()
    if uid:
        for a in db.list_analyses(Config.DB_PATH, uid, limit=1000):
            full = db.get_analysis(Config.DB_PATH, a["id"])
            sp = (full.get("file_meta") or {}).get("stored_path")
            if sp and os.path.exists(sp):
                try:
                    os.remove(sp)
                except OSError:
                    pass
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("index"))


# --------------------------------------------------------------------------- #
# Doctor dashboard + patient management
# --------------------------------------------------------------------------- #
def _doctor_overview(active, **extra):
    doctor_id = auth.current_user_id()
    return render_template(
        "dashboard.html", active=active,
        patients=db.list_patients_for_doctor(Config.DB_PATH, doctor_id),
        n_analyses=db.count_analyses_for_doctor(Config.DB_PATH, doctor_id),
        **extra,
    )


@app.route("/dashboard")
@auth.login_required
def dashboard():
    return _doctor_overview("dashboard")


@app.route("/patients")
@auth.login_required
def patients():
    return _doctor_overview("patients")


@app.route("/analysis/new")
@auth.login_required
def new_analysis():
    """Patient picker — a new analysis is always started from a patient."""
    return _doctor_overview("newanalysis", pick_hint=True)


@app.route("/analysis")
@auth.login_required
def analysis():
    """Legacy workspace entry point. Analyses are now patient-scoped, so send
    the doctor to pick a patient first (keeps old links/bookmarks working)."""
    flash("Select a patient to start a new EEG analysis.", "warning")
    return redirect(url_for("new_analysis"))


def _read_patient_form():
    """Parse + validate the shared add/edit patient form.

    Returns (fields, age_val, errors). age is kept as the raw string in
    `fields` so the form can be re-rendered on error.
    """
    fields = {
        "full_name": (request.form.get("full_name") or "").strip(),
        "age": (request.form.get("age") or "").strip(),
        "gender": (request.form.get("gender") or "").strip(),
        "contact": (request.form.get("contact") or "").strip(),
        "notes": (request.form.get("notes") or "").strip(),
    }
    errors = []
    if len(fields["full_name"]) < 2:
        errors.append("Please enter the patient's name.")
    age_val = None
    if fields["age"]:
        try:
            age_val = int(fields["age"])
            if age_val < 0 or age_val > 130:
                errors.append("Please enter a valid age (0–130).")
                age_val = None
        except ValueError:
            errors.append("Age must be a whole number.")
    return fields, age_val, errors


@app.route("/patients/new", methods=["GET", "POST"])
@auth.login_required
def patient_new():
    if request.method == "POST":
        fields, age_val, errors = _read_patient_form()
        if errors:
            for e in errors:
                flash(e, "error")
            return render_template("patient_form.html", active="patients",
                                   mode="new", patient=fields), 400
        pid = db.create_patient(
            Config.DB_PATH, auth.current_user_id(), fields["full_name"],
            age=age_val, gender=fields["gender"] or None,
            contact=fields["contact"] or None, notes=fields["notes"] or None,
        )
        flash("Patient added.", "success")
        return redirect(url_for("patient_detail", patient_id=pid))
    return render_template("patient_form.html", active="patients", mode="new", patient={})


@app.route("/patients/<int:patient_id>")
@auth.login_required
def patient_detail(patient_id):
    p = _owned_patient_or_404(patient_id)
    analyses = db.list_analyses(Config.DB_PATH, auth.current_user_id(),
                                limit=100, patient_id=patient_id)
    return render_template("patient.html", active="patients", patient=p, analyses=analyses)


@app.route("/patients/<int:patient_id>/edit", methods=["GET", "POST"])
@auth.login_required
def patient_edit(patient_id):
    p = _owned_patient_or_404(patient_id)
    if request.method == "POST":
        fields, age_val, errors = _read_patient_form()
        if errors:
            for e in errors:
                flash(e, "error")
            merged = dict(p)
            merged.update(fields)  # keep code/id, show attempted values
            return render_template("patient_form.html", active="patients",
                                   mode="edit", patient=merged), 400
        db.update_patient(Config.DB_PATH, patient_id, full_name=fields["full_name"],
                          age=age_val, gender=fields["gender"] or None,
                          contact=fields["contact"] or None, notes=fields["notes"] or None)
        flash("Patient updated.", "success")
        return redirect(url_for("patient_detail", patient_id=patient_id))
    return render_template("patient_form.html", active="patients", mode="edit", patient=p)


@app.route("/patients/<int:patient_id>/analysis")
@auth.login_required
def patient_analysis(patient_id):
    """The EEG screening workspace, scoped to one owned patient. This is the
    only entry point that lets an upload/analysis proceed."""
    p = _owned_patient_or_404(patient_id)
    return render_template("analysis.html", active="newanalysis",
                           model_ready=_model_ready(),
                           feature_labels=FEATURE_LABELS, patient=p)


@app.route("/patients/<int:patient_id>/history")
@auth.login_required
def patient_history(patient_id):
    p = _owned_patient_or_404(patient_id)
    analyses = db.list_analyses(Config.DB_PATH, auth.current_user_id(),
                                limit=200, patient_id=patient_id)
    return render_template("history.html", active="history", analyses=analyses,
                           patient=p, scope="patient")


@app.route("/history")
@auth.login_required
def history():
    """All of the logged-in doctor's analyses, including legacy/unassigned."""
    analyses = db.list_analyses(Config.DB_PATH, auth.current_user_id(), limit=200)
    return render_template("history.html", active="history", analyses=analyses,
                           patient=None, scope="all")


# --------------------------------------------------------------------------- #
# Analysis APIs
# --------------------------------------------------------------------------- #


@app.route("/upload-eeg", methods=["POST"])
@auth.login_required
def upload_eeg():
    # A new analysis is always tied to one of the doctor's own patients.
    patient_id_raw = (request.form.get("patient_id") or "").strip()
    if not patient_id_raw:
        return jsonify({"ok": False, "error":
                        "Please select a patient before running an analysis."}), 400
    try:
        patient = _owned_patient_or_404(int(patient_id_raw))  # 404 if not this doctor's
    except (ValueError, TypeError):
        return jsonify({"ok": False, "error": "Invalid patient reference."}), 400

    if "eeg_file" not in request.files:
        return jsonify({"ok": False, "error": "No file was provided."}), 400
    f = request.files["eeg_file"]
    if not f or f.filename == "":
        return jsonify({"ok": False, "error": "No file selected."}), 400

    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in Config.ALLOWED_EXTENSIONS:
        return jsonify({"ok": False, "error":
                        f"Unsupported format '{ext}'. Allowed: "
                        + ", ".join(sorted(Config.ALLOWED_EXTENSIONS))}), 400

    safe_name = secure_filename(f.filename) or ("eeg" + ext)
    stored_name = f"{uuid.uuid4().hex}_{safe_name}"
    stored_path = os.path.join(Config.UPLOAD_DIR, stored_name)
    f.save(stored_path)

    try:
        payload, status = _ingest_eeg(stored_path, f.filename, patient)
        if not payload.get("ok") and os.path.exists(stored_path):
            os.remove(stored_path)
        return jsonify(payload), status
    except eeg_io.EEGError as e:
        if os.path.exists(stored_path):
            os.remove(stored_path)
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception:  # noqa: BLE001
        app.logger.exception("EEG load failed")
        if os.path.exists(stored_path):
            os.remove(stored_path)
        return jsonify({"ok": False, "error":
                        "Could not process this EEG file. It may be corrupted "
                        "or in an unexpected layout."}), 400


@app.route("/extract-features", methods=["POST"])
@auth.login_required
def extract_features():
    data_in = request.get_json(silent=True) or {}
    a = _owned_analysis_or_404(int(data_in.get("analysis_id", 0)))
    stored_path = (a["file_meta"] or {}).get("stored_path")
    if not stored_path or not os.path.exists(stored_path):
        return jsonify({"ok": False, "error":
                        "Uploaded EEG is no longer available. Please re-upload."}), 400

    try:
        raw = eeg_io.load_raw(stored_path)
        mapping = eeg_io.map_channels(raw)
        data, sfreq = preprocessing.preprocess(raw, mapping)
        epochs = preprocessing.make_epochs(data, sfreq)
        per_epoch, averaged = features.extract_all(epochs, sfreq)
    except eeg_io.EEGError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception:  # noqa: BLE001
        app.logger.exception("Feature extraction failed")
        return jsonify({"ok": False, "error": "Feature extraction failed."}), 500

    advanced = None
    try:
        advanced = advanced_analysis.analyze_epochs(epochs, sfreq)
        advanced["charts"] = viz.advanced_charts(advanced)
    except Exception:  # preserve the original feature and prediction workflow
        app.logger.exception("Supplementary spectral analysis failed")

    feat_payload = {"per_epoch": per_epoch, "averaged": averaged,
                    "n_epochs": len(epochs), "advanced": advanced}
    db.update_analysis(Config.DB_PATH, a["id"], features=feat_payload)

    # Show a short, interpretable subset in the UI table (the model itself uses
    # the full ~32-dim vector). alpha_asymmetry is appended for the depression view.
    rows = [{"key": k, "label": FEATURE_LABELS.get(k, k),
             "desc": FEATURE_DESCRIPTIONS.get(k, ""),
             "value": round(averaged[k], 4)}
            for k in (DISPLAY_FEATURES + ["alpha_asymmetry"])]
    return jsonify({"ok": True, "analysis_id": a["id"], "n_epochs": len(epochs),
                    "features": rows, "averaged": averaged, "advanced": advanced})


@app.route("/analyze/alzheimer", methods=["POST"])
@auth.login_required
def analyze_alzheimer():
    if not _model_ready():
        return jsonify({"ok": False, "error":
                        "Model not available. Run: python models/train_model.py"}), 503
    data_in = request.get_json(silent=True) or {}
    a = _owned_analysis_or_404(int(data_in.get("analysis_id", 0)))
    feats = a.get("features")
    if not feats or not feats.get("per_epoch"):
        return jsonify({"ok": False, "error":
                        "Please extract features before running analysis."}), 400

    try:
        scaler, clf = classifier.load_alz_model(Config.ALZ_MODEL_PATH, Config.SCALER_PATH)
        result = classifier.classify_epochs(feats["per_epoch"], scaler, clf)
    except Exception:  # noqa: BLE001
        app.logger.exception("Alzheimer analysis failed")
        return jsonify({"ok": False, "error": "Alzheimer's analysis failed."}), 500

    avg = feats["averaged"]
    result["features"] = [{"key": k, "label": FEATURE_LABELS.get(k, k),
                           "desc": FEATURE_DESCRIPTIONS.get(k, ""),
                           "value": round(avg[k], 4)} for k in DISPLAY_FEATURES]
    result["model_info"] = {
        "estimator": f"{type(clf).__module__}.{type(clf).__name__}",
        "preprocessor": str(scaler),
        "input_feature_count": len(classifier.ALZ_FEATURE_ORDER),
        "input_feature_order": list(classifier.ALZ_FEATURE_ORDER),
        "decision_rule": "Existing majority rule: Abnormal when at least 50% of epochs are class 1.",
    }
    try:
        feature_cache = os.path.join(Config.MODELS_DIR, "ds004504_features.csv")
        result["xai"] = xai.explain_epochs(
            feats["per_epoch"], scaler, clf, feature_csv=feature_cache,
        )
    except xai.ExplanationUnavailable as exc:
        result["xai"] = {
            "available": False,
            "reason": str(exc),
        }
    except Exception:  # XAI must never change or block the established prediction
        app.logger.exception("Faithful model explanation failed")
        result["xai"] = {
            "available": False,
            "reason": "The real estimator prediction succeeded, but its explanation could not be rendered.",
        }
    db.update_analysis(Config.DB_PATH, a["id"], alz_result=result)
    return jsonify({"ok": True, "analysis_id": a["id"], "result": result})


@app.route("/analyze/depression", methods=["POST"])
@auth.login_required
def analyze_depression():
    data_in = request.get_json(silent=True) or {}
    a = _owned_analysis_or_404(int(data_in.get("analysis_id", 0)))
    feats = a.get("features")
    if not feats or "averaged" not in feats:
        return jsonify({"ok": False, "error":
                        "Please extract features before running analysis."}), 400

    result = depression.depression_risk(feats["averaged"]["alpha_asymmetry"])
    db.update_analysis(Config.DB_PATH, a["id"], dep_result=result)
    return jsonify({"ok": True, "analysis_id": a["id"], "result": result})


# --------------------------------------------------------------------------- #
# Results + report
# --------------------------------------------------------------------------- #
@app.route("/results/<int:analysis_id>")
@auth.login_required
def results(analysis_id):
    a = _owned_analysis_or_404(analysis_id)
    meta = a.get("file_meta") or {}
    feat_payload = a.get("features") or {}
    return render_template("result.html", active="history", a=a,
                           waveform=meta.get("waveform"),
                           raw_waveform=meta.get("raw_waveform"),
                           comparison_waveform=meta.get("comparison_waveform"),
                           signal_preview=meta.get("signal_preview"),
                           quality=meta.get("quality"),
                           advanced=feat_payload.get("advanced"),
                           patient=_patient_for_analysis(a),
                           feature_labels=FEATURE_LABELS)


@app.route("/report/<int:analysis_id>")
@auth.login_required
def report(analysis_id):
    a = _owned_analysis_or_404(analysis_id)
    meta = a.get("file_meta") or {}
    feat_payload = a.get("features") or {}
    return render_template("report.html", a=a, meta=meta,
                           waveform=meta.get("waveform"),
                           comparison_waveform=meta.get("comparison_waveform"),
                           quality=meta.get("quality"),
                           advanced=feat_payload.get("advanced"),
                           feature_labels=FEATURE_LABELS,
                           user=_current_user(),
                           patient=_patient_for_analysis(a))


@app.route("/analysis/<int:analysis_id>/features.csv")
@auth.login_required
def export_features_csv(analysis_id):
    """Export the exact per-epoch model features in their fixed input order."""
    a = _owned_analysis_or_404(analysis_id)
    feat_payload = a.get("features") or {}
    rows = feat_payload.get("per_epoch") or []
    if not rows:
        abort(404)
    columns = ["epoch"] + list(classifier.ALZ_FEATURE_ORDER) + ["alpha_asymmetry"]
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=columns)
    writer.writeheader()
    for index, row in enumerate(rows, 1):
        writer.writerow({"epoch": index, **{key: row.get(key) for key in columns[1:]}})
    filename = f"NeuroDetect_analysis_{analysis_id}_features.csv"
    return Response(
        out.getvalue(), mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
@app.route("/metrics")
@auth.login_required
def metrics():
    m = _load_metrics()
    charts = None
    if m:
        from neuro import metrics_viz
        charts = metrics_viz.all_charts(m)
    return render_template("metrics.html", active="metrics", metrics=m, charts=charts)


@app.route("/api/metrics")
@auth.login_required
def api_metrics():
    m = _load_metrics()
    if not m:
        return jsonify({"ok": False, "error": "No metrics available."}), 404
    return jsonify({"ok": True, "metrics": m})


@app.route("/confusion-matrix")
@auth.login_required
def confusion_matrix_api():
    m = _load_metrics()
    if not m:
        return jsonify({"ok": False, "error": "No metrics available."}), 404
    return jsonify({"ok": True, "confusion_matrix": m["confusion_matrix"],
                    "accuracy": m["test_accuracy"], "precision": m["precision"],
                    "recall": m["recall"], "f1": m["f1"]})


# --------------------------------------------------------------------------- #
# Error handlers (never leak tracebacks)
# --------------------------------------------------------------------------- #
@app.errorhandler(413)
def too_large(_e):
    return jsonify({"ok": False, "error": "File is too large (200 MB limit)."}), 413


@app.errorhandler(404)
def not_found(_e):
    if request.path.startswith(("/upload", "/extract", "/analyze", "/api")):
        return jsonify({"ok": False, "error": "Not found."}), 404
    return render_template("error.html", code=404,
                           message="Page not found."), 404


@app.errorhandler(500)
def server_error(_e):
    return render_template("error.html", code=500,
                           message="Something went wrong on the server."), 500


if __name__ == "__main__":
    # debug defaults OFF so the custom error pages are used and no traceback or
    # filesystem path is ever shown to a user. Set NEURODETECT_DEBUG=1 for the
    # interactive debugger during development.
    debug = os.environ.get("NEURODETECT_DEBUG") == "1"
    app.run(host="127.0.0.1", port=5000, debug=debug, use_reloader=debug)
