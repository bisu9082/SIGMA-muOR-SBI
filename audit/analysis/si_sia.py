"""Formal structural identifiability of the five-state model.
The system is linear with constant coefficients, so the input-output map is a scalar
rational transfer function and identifiability can be decided exactly."""
import sympy as sp
a,koff,kpe,kdp,kbc,kmb,ke,kr,s=sp.symbols('a k_off k_peff k_dp k_bc k_mb k_e k_r s',positive=True)
A=sp.Matrix([[-(a+koff+kpe), kdp-a, -a, -a],
             [ kpe, -(kdp+kbc), kmb, 0],
             [ 0, kbc, -(kmb+ke), 0],
             [ 0, 0, ke, -kr]])
b=sp.Matrix([a,0,0,0]); c=sp.Matrix([[0,0,0,1]])     # observable z = f_i
H=sp.simplify((c*(s*sp.eye(4)-A).inv()*b)[0,0])
num,den=sp.fraction(sp.cancel(sp.together(H)))
num=sp.Poly(sp.expand(num),s); den=sp.Poly(sp.expand(den),s)
print("전달함수 H(s) = N(s)/D(s)")
print("  N 차수",num.degree()," D 차수",den.degree())
print("\nN(s) 계수 (s^k 내림차순):")
for k,co in zip(range(num.degree(),-1,-1),num.all_coeffs()): print(f"   s^{k}: {sp.factor(co)}")
print("\nD(s) 계수 (monic 정규화 후):")
dc=[sp.simplify(x/den.all_coeffs()[0]) for x in den.all_coeffs()]
for k,co in zip(range(den.degree(),-1,-1),dc): print(f"   s^{k}: {sp.expand(co)}")

print("\n=== 고정 세포 파라미터를 아는 경우: 미지수 (a, k_off, k_peff) ===")
sub={kdp:sp.Rational(5,1000),kbc:5,kmb:sp.Rational(2,100),ke:sp.Rational(3,1000),kr:sp.Rational(1,1000)}
d1=sp.expand(dc[1].subs(sub)); d2=sp.expand(dc[2].subs(sub)); d3=sp.expand(dc[3].subs(sub))
n0=sp.factor(num.all_coeffs()[-1].subs(sub))
print("  D의 s^3 계수 =",sp.nsimplify(d1,rational=False))
print("  D의 s^2 계수 =",sp.nsimplify(d2,rational=False))
print("  N의 s^0 계수 =",n0)
A1,A2,A3=sp.symbols('c1 c2 c3',positive=True)
sol=sp.solve([sp.Eq(d1,A1),sp.Eq(d2,A2),sp.Eq(sp.expand(dc[3].subs(sub)),A3)],[a,koff,kpe],dict=True)
print(f"\n  계수 3개로부터 (a,k_off,k_peff) 해의 개수 = {len(sol)}")
for i,so in enumerate(sol):
    print(f"   해 {i+1}: a={sp.simplify(so[a])}")
    print(f"           k_off={sp.simplify(so[koff])}")
    print(f"           k_peff={sp.simplify(so[kpe])}")
print("\n=== k_beta 와 c_beta ===")
print("  두 파라미터는 오직 곱 k_bc = k_beta*c_beta 로만 등장 → 개별 식별 불가 (곱만 식별 가능)")
