from labs.Noise_Laboratory.noise_generation import NoiseConfig

CASES = {k: NoiseConfig(k) for k in ("powerline", "gaussian", "baseline", "impulse")}
CASES["intermittent"] = NoiseConfig("powerline", intervals=((10,20),(40,60)),
                                    fade=.1, scope="active")
