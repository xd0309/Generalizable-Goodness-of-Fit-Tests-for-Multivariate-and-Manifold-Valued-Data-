clear
load alpha.mat
r = 15;
i = fix(r/2)+1;
syms x
eqn = 0;
while i <= r
    eqn = eqn+nck(r,i)*x^i*(1-x)^(r-i);
    i = i+1;    
end
eqn = eqn ==0.05;
x = solve(eqn)
Rnumeric = vpa(x)
0.3250
0.3000

alpha = [0.0500    0.2236    0.1353    0.2486    0.1893    0.2713    0.2253    0.2892    0.2514    0.3035    0.2712    0.3152    0.2870 0.3250 0.3000];


