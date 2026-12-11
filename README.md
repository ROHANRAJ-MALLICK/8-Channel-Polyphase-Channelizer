# 8-Channel-Polyphase-Channelizer
Designed a synthesizable 8-channel critically sampled polyphase channelizer in Verilog (32-tap arbitrary Q1.15 prototype filter, 8-point FFT) with runtime coefficient loading and a serialized complex-bin output, sustaining 1 sample/cycle with no back-pressure.

Derived the arithmetic cost of polyphase FIR + real-input radix-2 DIF FFT as 34 multipliers and 44 adders per frame, a 15.1x / 11.3x reduction against generic direct-form channels (512 / 496) and 7.5x / 7.0x against a trivial-twiddle-aware direct form.

Proved a worst-case FFT error bound and chose a 19-bit exact datapath with a multiplierless 1/√2 constant (C = 11585, 5-adder shift-add). This guarantees ≤1 LSB, 2x margin on the ±2 LSB spec, and was checked bit-true against a float64 FFT over 800,000 adversarial vectors.

Architected a transposed polyphase FIR using 4 multipliers at folding factor 8 and 100% utilization, with an 8-entry partial-sum ring and bit-exact round-half-even (tie-clear, bias folded into the accumulator). The full 10-step pipeline gives 7-cycle input-to-first-bin latency.

Built a Python golden model and hex stimulus generator (single-tone, multi-tone, noisy, full-scale stress) with a self-checking testbench, then closed timing at 100 MHz with Yosys and OpenSTA on Nangate 45nm
