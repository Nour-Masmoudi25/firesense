"""Tests hors ligne des scripts EC2 du dashboard (aucun appel AWS).

Lancer :  python -m unittest tests.test_ec2_scripts -v
"""
import re
import subprocess
import unittest
from pathlib import Path

INFRA = Path(__file__).resolve().parents[1] / "infra"


def bash_works():
    """Sur Windows sans distribution Linux, bash existe mais ne démarre pas : on saute alors ces tests."""
    try:
        result = subprocess.run(["bash", "-c", "echo ok"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.stdout.strip() == "ok"


HAS_BASH = bash_works()
START = (INFRA / "ec2_dashboard_start.sh").read_text(encoding="utf-8")
STOP = (INFRA / "ec2_dashboard_stop.sh").read_text(encoding="utf-8")


class Ec2ScriptTests(unittest.TestCase):
    @unittest.skipUnless(HAS_BASH, "bash indisponible sur cette machine")
    def test_bash_syntax_is_valid(self):
        for name in ("ec2_dashboard_start.sh", "ec2_dashboard_stop.sh"):
            result = subprocess.run(["bash", "-n", str(INFRA / name)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_machine_deletes_itself(self):
        self.assertIn("--instance-initiated-shutdown-behavior terminate", START)
        self.assertRegex(START, r"shutdown -P \+\$\(\(HOURS \* 60\)\)")

    def test_port_is_open_to_one_ip_only(self):
        self.assertIn('--cidr "$MY_IP/32"', START)
        self.assertNotIn("0.0.0.0/0", START)
        self.assertEqual(len(re.findall(r"authorize-security-group-ingress", START)), 1)

    def test_zone_is_chosen_among_zones_offering_the_instance_type(self):
        self.assertIn("describe-instance-type-offerings", START)
        self.assertIn('--instance-type "$TYPE"', START)
        self.assertLess(START.index("describe-instance-type-offerings"), START.index("create-security-group"))

    def test_pip_ignores_system_packages_installed_by_rpm(self):
        # sans cela, pip échoue sur "Cannot uninstall requests ... installed by rpm" et streamlit n'est pas installé
        self.assertIn("pip3 install --ignore-installed streamlit", START)

    def test_exact_fire_points_are_loaded_when_present(self):
        self.assertIn("gunzip -c share/fire_points.csv.gz > data/fire_points.csv", START)
        self.assertIn("[ -f share/fire_points.csv.gz ]", START)   # sans le fichier, l'appli reste en mode "centre des zones"

    def test_groq_key_comes_from_environment_and_is_never_printed(self):
        self.assertIn('GROQ_KEY="${GROQ_API_KEY:-}"', START)
        self.assertNotRegex(START, r"gsk_[A-Za-z0-9]{6,}")                 # aucune vraie clé écrite dans le fichier
        for line in START.splitlines():
            if line.strip().startswith(("echo", "printf")) and "$GROQ_KEY" in line:
                self.fail(f"la clé ne doit jamais être affichée : {line}")
        self.assertIn("chmod 600 .env", START)

    def test_groq_key_is_validated_before_going_into_the_machine_script(self):
        self.assertIn("^[A-Za-z0-9_-]+$", START)
        self.assertLess(START.index("^[A-Za-z0-9_-]+$"), START.index("USERDATA="))

    def test_start_script_never_deletes(self):
        for word in ("terminate-instances", "delete-security-group", "rb --force"):
            self.assertNotIn(word, START)

    def test_stop_script_only_touches_the_dashboard(self):
        self.assertIn('NAME="firesense-dashboard"', STOP)
        self.assertNotIn("s3 rb", STOP)
        self.assertNotIn("delete-stack", STOP)

    @unittest.skipUnless(HAS_BASH, "bash indisponible sur cette machine")
    def test_start_refuses_a_bad_ip_without_calling_aws(self):
        result = subprocess.run(["bash", str(INFRA / "ec2_dashboard_start.sh"), "pas-une-ip"],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("IP invalide", result.stdout)


if __name__ == "__main__":
    unittest.main()
