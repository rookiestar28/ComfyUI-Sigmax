from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

import tomli as tomllib

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_DEV_DEPENDENCIES = [
    "build>=1.5,<1.6",
    "detect-secrets>=1.5,<1.6",
    "mypy>=2.3,<2.4",
    "pre-commit>=4.6,<4.7",
    "pytest>=9.1,<9.2",
    "pytest-cov>=7.1,<7.2",
    "ruff>=0.16,<0.17",
    "tomli>=2.4,<2.5",
]

EXPECTED_HOOK_REVISIONS = {
    "https://github.com/pre-commit/pre-commit-hooks": (
        "3e8a8703264a2f4a69428a0aa4dcb512790b2c8c"  # pragma: allowlist secret
    ),
    "https://github.com/Yelp/detect-secrets": (
        "68e8b45440415753fff70a312ece8da92ba85b4a"  # pragma: allowlist secret
    ),
    "https://github.com/astral-sh/ruff-pre-commit": (
        "cb8c523fd4835aba42af70f4cad5568db4df0b6c"  # pragma: allowlist secret
    ),
    "https://github.com/pre-commit/mirrors-mypy": (
        "41e691678310dfd3833f7ab4e180ddb014310356"  # pragma: allowlist secret
    ),
}


class QualityConfigurationTests(unittest.TestCase):
    def test_pyproject_quality_contract(self) -> None:
        with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as stream:
            metadata = tomllib.load(stream)

        project = metadata["project"]
        self.assertEqual([], project["dependencies"])
        self.assertEqual(
            EXPECTED_DEV_DEPENDENCIES,
            project["optional-dependencies"]["dev"],
        )

        tools = metadata["tool"]
        self.assertEqual("py310", tools["ruff"]["target-version"])
        self.assertEqual(
            ["E4", "E7", "E9", "F", "I", "UP", "B", "S", "SIM", "RUF"],
            tools["ruff"]["lint"]["select"],
        )
        self.assertTrue(tools["mypy"]["strict"])
        self.assertEqual("3.10", tools["mypy"]["python_version"])
        self.assertTrue(tools["pytest"]["ini_options"]["strict_config"])
        self.assertTrue(tools["pytest"]["ini_options"]["strict_markers"])
        self.assertTrue(tools["coverage"]["run"]["branch"])
        self.assertEqual(["comfyui_sigmax"], tools["coverage"]["run"]["source"])

    def test_pre_commit_contract_uses_immutable_revisions(self) -> None:
        config_path = REPOSITORY_ROOT / ".pre-commit-config.yaml"
        self.assertTrue(config_path.is_file())
        config = config_path.read_text(encoding="utf-8")

        for repository, revision in EXPECTED_HOOK_REVISIONS.items():
            with self.subTest(repository=repository):
                block_pattern = (
                    rf"repo:\s*{re.escape(repository)}"
                    rf"[\s\S]*?rev:\s*{revision}"
                )
                self.assertRegex(config, block_pattern)

        for hook_id in (
            "check-ast",
            "check-toml",
            "check-yaml",
            "detect-secrets",
            "ruff-check",
            "ruff-format",
            "mypy",
        ):
            with self.subTest(hook_id=hook_id):
                self.assertRegex(config, rf"id:\s*{re.escape(hook_id)}(?:\s|$)")

        self.assertRegex(
            config,
            r"id:\s*mypy[\s\S]*?additional_dependencies:"
            r"[\s\S]*?pytest==9\.1\.1",
        )

    def test_secret_baseline_is_valid_and_reviewable(self) -> None:
        baseline_path = REPOSITORY_ROOT / ".secrets.baseline"
        self.assertTrue(baseline_path.is_file())
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))

        self.assertEqual("1.5.0", baseline["version"])
        self.assertIsInstance(baseline["plugins_used"], list)
        self.assertIsInstance(baseline["filters_used"], list)
        normalized_results = {
            path.replace("\\", "/"): [
                {
                    **finding,
                    "filename": finding["filename"].replace("\\", "/"),
                }
                for finding in findings
            ]
            for path, findings in baseline["results"].items()
        }
        # IMPORTANT: preserve the exact legacy baseline below; accepting arbitrary new findings
        # would turn this reviewed public-hash exception into a credential-scan bypass.
        golden_path = "tests/golden/qwen_native_v1.json"
        golden_findings = normalized_results.pop(golden_path)
        golden_text = (REPOSITORY_ROOT / golden_path).read_text(encoding="utf-8")
        expected_golden_findings = [
            {
                "type": "Hex High Entropy String",
                "filename": golden_path,
                "hashed_secret": hashlib.sha1(
                    match.group(1).encode("utf-8"), usedforsecurity=False
                ).hexdigest(),
                "is_verified": True,
                "is_secret": False,
                "line_number": number,
            }
            for number, line in enumerate(golden_text.splitlines(), start=1)
            if (match := re.search(r'"([0-9a-f]{40}|[0-9a-f]{64})"', line))
        ]
        self.assertEqual(23, len(expected_golden_findings))
        self.assertEqual(expected_golden_findings, golden_findings)
        from comfyui_sigmax.profiles.qwen_native import (
            QWEN21_DIFFUSERS_REVISION,
            QWEN_NATIVE_COMFYUI_REVISION,
        )

        manifest_path = "comfyui_sigmax/registry/release_manifest_v1.json"
        manifest_findings = normalized_results.pop(manifest_path)
        self.assertEqual(
            sorted(manifest_findings, key=lambda row: row["hashed_secret"]),
            sorted(
                [
                    {
                        "type": "Hex High Entropy String",
                        "filename": manifest_path,
                        "hashed_secret": hashlib.sha1(
                            revision.encode(), usedforsecurity=False
                        ).hexdigest(),
                        "is_verified": True,
                        "is_secret": False,
                        "line_number": 1,
                    }
                    for revision in (QWEN_NATIVE_COMFYUI_REVISION, QWEN21_DIFFUSERS_REVISION)
                ],
                key=lambda row: row["hashed_secret"],
            ),
        )
        from comfyui_sigmax.profiles.minimax_h3 import MINIMAX_H3_COMFYUI_REVISION
        from comfyui_sigmax.profiles.minimax_h3_pdd_image import (
            MINIMAX_H3_IMAGE_COMFYUI_SIMPLE_SCHEMA,
            MINIMAX_H3_IMAGE_OFFICIAL_SCHEMA,
            P_IMAGE_OSS_OFFICIAL_SCHEMA,
        )

        h3_image_revision = MINIMAX_H3_IMAGE_OFFICIAL_SCHEMA.software_sources[0].revision
        p_image_revision = P_IMAGE_OSS_OFFICIAL_SCHEMA.software_sources[0].revision
        current_host_revision = MINIMAX_H3_IMAGE_COMFYUI_SIMPLE_SCHEMA.frameworks[0].revision
        pdd_public_revisions = {
            "comfyui_sigmax/workflows/fixtures.json": (h3_image_revision, p_image_revision),
            "comfyui_sigmax/workflows/minimax-h3-image-pdd6-model-free.json": (h3_image_revision,),
            "comfyui_sigmax/workflows/p-image-oss-pdd8-model-free.json": (p_image_revision,),
            "scripts/run_comfyui_e2e.py": (MINIMAX_H3_COMFYUI_REVISION, current_host_revision),
        }
        # Accept only the pinned source revision at its exact path and quoted occurrence.
        # Unrelated findings still reach the exact legacy baseline comparison below.
        for path, revisions in pdd_public_revisions.items():
            lines = (REPOSITORY_ROOT / path).read_text(encoding="utf-8").splitlines()
            expected_findings: list[dict[str, object]] = []
            for revision in revisions:
                positions = [
                    number for number, line in enumerate(lines, start=1) if f'"{revision}"' in line
                ]
                self.assertEqual(1, len(positions), path)
                expected_findings.append(
                    {
                        "type": "Hex High Entropy String",
                        "filename": path,
                        "hashed_secret": hashlib.sha1(
                            revision.encode(), usedforsecurity=False
                        ).hexdigest(),
                        "is_verified": False,
                        "is_secret": False,
                        "line_number": positions[0],
                    }
                )
            self.assertEqual(expected_findings, normalized_results.pop(path), path)

        expected_hash = "024469e0164c7a1285a3177a3ab35c7b110d39b9"  # pragma: allowlist secret
        head_hash = "ba2d9a512ac48100b11ca25836a795bc97546b8a"  # pragma: allowlist secret
        release_hash = "985aa069eea4d28101857c9f25efd3f7574c971c"  # pragma: allowlist secret
        anima_repository_hash = (
            "4e88ff4cb19447d3a5423e07847e8f8dab9f0b6b"  # pragma: allowlist secret
        )
        anima_diffusers_hash = (
            "f58458136cb7e75d5ca36d42759b1a3bad4dd74f"  # pragma: allowlist secret
        )
        wan21_repository_hash = (
            "5c2a1ae717b4a560a897024cd35315259a766130"  # pragma: allowlist secret
        )
        wan22_repository_hash = (
            "82646227edf451d1da04d45e198a1071c461a6c1"  # pragma: allowlist secret
        )
        wan22_animate_repository_hash = (
            "d82bef7b9bbd264a45dcfb6bd6651645ded29a7e"  # pragma: allowlist secret
        )
        wan_comfyui_hash = "ba2d9a512ac48100b11ca25836a795bc97546b8a"  # pragma: allowlist secret
        wan_diffusers_hash = "ef2388a309fa35d5401f5952a447ca13a96ee801"  # pragma: allowlist secret
        ltx_hashes = (
            "2cedf17c05af3a8b11f738b4746985d81e08ff44",  # pragma: allowlist secret
            "b1e22121b8440cc48bc6387d84f254188c856108",  # pragma: allowlist secret
            "63bc0d3b0f7d8c8b475225756a6701797e0122a6",  # pragma: allowlist secret
            "f80165277d2a802b2db0856b95bf5b014bb712fa",  # pragma: allowlist secret
            "595b4862674273ee25a07b9c1c2018a68d79874a",  # pragma: allowlist secret
            "ba2d9a512ac48100b11ca25836a795bc97546b8a",  # pragma: allowlist secret
            "ef2388a309fa35d5401f5952a447ca13a96ee801",  # pragma: allowlist secret
        )
        minimax_h3_hashes = (
            "6853b500b7ed4f0a6291babd81cd37940c265566",  # pragma: allowlist secret
            "1f5461784787d4587c48143cf68c637fb1752cd5",  # pragma: allowlist secret
            "4aba5a3e4afbe9d4fe928623e8cf4e9eb8a25359",  # pragma: allowlist secret
            "96adb36fe680bfa98858d65570e344b479357358",  # pragma: allowlist secret
        )
        self.assertEqual(
            {
                "comfyui_sigmax/workflows/host_baseline.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "comfyui_sigmax/workflows/host_baseline.json",
                        "hashed_secret": expected_hash,
                        "is_verified": False,
                        "line_number": 4,
                    }
                ],
                "comfyui_sigmax/workflows/validation.py": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "comfyui_sigmax/workflows/validation.py",
                        "hashed_secret": expected_hash,
                        "is_verified": False,
                        "line_number": 37,
                    }
                ],
                "tests/compatibility/fixtures/comfyui_head_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/compatibility/fixtures/comfyui_head_v1.json",
                        "hashed_secret": head_hash,
                        "is_verified": False,
                        "line_number": 1,
                    }
                ],
                "tests/compatibility/fixtures/comfyui_release_v0292_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": ("tests/compatibility/fixtures/comfyui_release_v0292_v1.json"),
                        "hashed_secret": release_hash,
                        "is_verified": False,
                        "line_number": 1,
                    }
                ],
                "tests/compatibility/fixtures/dependency_compatibility_evidence_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": (
                            "tests/compatibility/fixtures/dependency_compatibility_evidence_v1.json"
                        ),
                        "hashed_secret": head_hash,
                        "is_verified": False,
                        "line_number": 52,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": (
                            "tests/compatibility/fixtures/dependency_compatibility_evidence_v1.json"
                        ),
                        "hashed_secret": release_hash,
                        "is_verified": False,
                        "line_number": 72,
                    },
                ],
                "tests/golden/anima_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/anima_v1.json",
                        "hashed_secret": anima_repository_hash,
                        "is_verified": False,
                        "line_number": 4,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/anima_v1.json",
                        "hashed_secret": anima_diffusers_hash,
                        "is_verified": False,
                        "line_number": 5,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/anima_v1.json",
                        "hashed_secret": head_hash,
                        "is_verified": False,
                        "line_number": 6,
                    },
                ],
                "tests/golden/ltx_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/ltx_v1.json",
                        "hashed_secret": value,
                        "is_verified": False,
                        "line_number": index,
                    }
                    for index, value in enumerate(ltx_hashes, start=4)
                ],
                "tests/golden/minimax_h3_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/minimax_h3_v1.json",
                        "hashed_secret": value,
                        "is_verified": False,
                        "line_number": index,
                    }
                    for index, value in enumerate(minimax_h3_hashes, start=4)
                ],
                "tests/golden/test_anima_phase0_goldens.py": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/test_anima_phase0_goldens.py",
                        "hashed_secret": anima_repository_hash,
                        "is_verified": False,
                        "line_number": 30,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/test_anima_phase0_goldens.py",
                        "hashed_secret": anima_diffusers_hash,
                        "is_verified": False,
                        "line_number": 31,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/test_anima_phase0_goldens.py",
                        "hashed_secret": head_hash,
                        "is_verified": False,
                        "line_number": 32,
                    },
                ],
                "tests/golden/wan_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_v1.json",
                        "hashed_secret": wan21_repository_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_v1.json",
                        "hashed_secret": wan22_repository_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_v1.json",
                        "hashed_secret": wan_comfyui_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_v1.json",
                        "hashed_secret": wan_diffusers_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                ],
                "tests/golden/wan_m6_10_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_m6_10_v1.json",
                        "hashed_secret": wan21_repository_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_m6_10_v1.json",
                        "hashed_secret": wan22_repository_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                ],
                "tests/golden/wan_m6_11_v1.json": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_m6_11_v1.json",
                        "hashed_secret": wan22_repository_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/golden/wan_m6_11_v1.json",
                        "hashed_secret": wan22_animate_repository_hash,
                        "is_verified": False,
                        "line_number": 1,
                    },
                ],
                "tests/parity/test_anima_phase0_parity.py": [
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/parity/test_anima_phase0_parity.py",
                        "hashed_secret": anima_repository_hash,
                        "is_verified": False,
                        "line_number": 42,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/parity/test_anima_phase0_parity.py",
                        "hashed_secret": anima_diffusers_hash,
                        "is_verified": False,
                        "line_number": 43,
                    },
                    {
                        "type": "Hex High Entropy String",
                        "filename": "tests/parity/test_anima_phase0_parity.py",
                        "hashed_secret": head_hash,
                        "is_verified": False,
                        "line_number": 44,
                    },
                ],
            },
            normalized_results,
        )


if __name__ == "__main__":
    unittest.main()
