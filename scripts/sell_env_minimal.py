"""Minimal example: reset and step the sell-only environment with a TWAP-like schedule."""
import numpy as np

from qrm_sell import SellOnlyQRMEnv

env = SellOnlyQRMEnv(regime="repo_default", render_mode="ansi")
obs, info = env.reset(seed=7)
print("model:", info["model"])
print(env.render())

per_step = env.N / env.n_decisions
done = False
while not done:
    obs, reward, done, truncated, info = env.step(np.array([per_step]))
    print(f"t={info['time']:6.1f}s  asked={info['requested']:7.0f}  sold={info['executed']:7.0f} "
          f"unfilled={info['unfilled']:5.0f}{'(' + info['unfilled_reason'] + ')' if info['unfilled'] else ''}"
          f"  fills={[(f['depth'], round(f['price'], 2), f['shares']) for f in info['fills']]}"
          f"  bid_depleted={info['best_bid_depleted']}  inv={info['inventory']:7.0f}  cash={info['cash']:,.2f}")

if info["forced_liquidation"]:
    fl = info["forced_liquidation"]
    print(f"terminal market sell at T: executed {fl['executed']:.0f}, unfilled {fl['unfilled']:.0f}")
print(f"proceeds={env.cash:,.2f}  unliquidated={info['unliquidated_inventory']:.0f}  "
      f"arrival mid x N = {100.005 * env.N:,.2f}")
print(env.render())
