% Task 3: compare forward Euler (FE) and semi-implicit Euler (SI) with the
% travelling wave from Task 2.
% Same discretisation as AC_Solver.m, but with the exact initial condition
% and boundary values u(a) = 1, u(b) = 0.  Takes a couple of minutes.

eps = 0.01; a = -2; b = 4; T = 10;
c = 3*eps/sqrt(2);                                  % wave speed from Task 2
exact = @(x,t) 0.5*(1 - tanh((x - c*t)/(2*sqrt(2)*eps)));
methods = {'FE', 'SI'};

%% (a) Error at T = 10 with h = 0.005, tau = 0.001
h = 0.005; tau = 0.001;
x = linspace(a, b, round((b-a)/h)+1)';
figure
subplot(2,2,1); hold on
for k = 1:2
    U = ac_solve(h, tau, T, exact(x,0), methods{k});
    u = U(:,end);
    j = find(u < 0.5, 1);                           % front: where u = 1/2
    front = x(j-1) + (0.5 - u(j-1))*h/(u(j) - u(j-1));
    fprintf('%s: max error %.2e, front %.5f (exact %.5f)\n', ...
            methods{k}, max(abs(u - exact(x,T))), front, c*T);
    plot(x, u - exact(x,T))
end
xlim([0 0.42]); xlabel('x'); ylabel('U - u(x,T)'); legend(methods)
title('(a) Error at T = 10, h = 0.005, \tau = 0.001')

%% (b) Error against h, with tau = 1e-4 so the time error is negligible
hs = [0.02 0.01 0.005 0.0025];
errH = zeros(2, length(hs));
for i = 1:length(hs)
    x = linspace(a, b, round((b-a)/hs(i))+1)';
    for k = 1:2
        U = ac_solve(hs(i), 1e-4, T, exact(x,0), methods{k});
        errH(k,i) = max(abs(U(:,end) - exact(x,T)));
    end
end
disp('error against h (rows FE, SI):'); disp(errH)
subplot(2,2,2)
loglog(hs, errH, 'o-', hs, 150*hs.^2, 'k:')
xlabel('h'); ylabel('max error at T'); legend('FE', 'SI', 'O(h^2)')
title('(b) Space, \tau = 10^{-4}')

%% (c) Error against tau, with h = 0.001 so the space error is negligible
% (FE only below its stability limit h^2/(2 eps^2) = 0.005)
h = 0.001;
x = linspace(a, b, round((b-a)/h)+1)';
tausFE = [0.0025 0.00125 0.000625];
tausSI = [0.04 0.02 0.01 0.005 0.0025];
errFE = zeros(size(tausFE)); errSI = zeros(size(tausSI));
for i = 1:length(tausFE)
    U = ac_solve(h, tausFE(i), T, exact(x,0), 'FE');
    errFE(i) = max(abs(U(:,end) - exact(x,T)));
end
for i = 1:length(tausSI)
    U = ac_solve(h, tausSI(i), T, exact(x,0), 'SI');
    errSI(i) = max(abs(U(:,end) - exact(x,T)));
end
disp('error against tau, FE:'); disp(errFE)
disp('error against tau, SI:'); disp(errSI)
subplot(2,2,3)
loglog(tausFE, errFE, 'o-', tausSI, errSI, 's-', tausSI, 2*tausSI, 'k:')
xlabel('\tau'); ylabel('max error at T'); legend('FE', 'SI', 'O(\tau)')
title('(c) Time, h = 0.001')

%% (d) Front speed: exact initial condition against a step, up to t = 40
h = 0.005; tau = 0.01; T2 = 40;
x = linspace(a, b, round((b-a)/h)+1)';
inits = {exact(x,0), double(x < 0)};
subplot(2,2,4); hold on
for k = 1:2
    U = ac_solve(h, tau, T2, inits{k}, 'SI');   % columns at t = 0, 1, ..., 40
    front = zeros(1, T2+1);
    for n = 1:T2+1
        j = find(U(:,n) < 0.5, 1);
        front(n) = x(j-1) + (0.5 - U(j-1,n))*h/(U(j,n) - U(j-1,n));
    end
    speed = diff(front);                        % distance moved per unit time
    fprintf('speed/c at t = 10, 20, 40: %.3f %.3f %.3f\n', speed([10 20 40])/c);
    plot(1:T2, speed/c)
end
plot([0 T2], [1 1], 'k:', [0 T2], 2*eps/c*[1 1], 'k-.')
ylim([0.75 1.05]); xlabel('t'); ylabel('front speed / c')
legend('exact IC', 'step IC', 'c', '2\epsilon', 'Location', 'southeast')
title('(d) Front speed, SI, h = 0.005, \tau = 0.01')

print('-dpdf', '-bestfit', 'fig_stage3.pdf')


function U = ac_solve(h, tau, T, u0, method)
% Solves u_t = eps^2 u_xx + u - u^3 with FE or SI, as in AC_Solver.m.
% Returns the solution at t = 0, 1, 2, ..., T (one column per time).
% The boundary rows of lap are zero, so the boundary values stay fixed:
% 1 and 0 are both roots of u - u^3.
eps = 0.01;
N = length(u0);
e = ones(N,1);
lap = spdiags([e -2*e e], -1:1, N, N)/h^2;
lap(1,:) = 0; lap(N,:) = 0;
A = speye(N) - tau*eps^2*lap;            % matrix for SI (speye keeps it sparse)
u = u0;
nper = round(1/tau);                     % time steps per unit time
U = zeros(N, T+1); U(:,1) = u;
for n = 1:round(T/tau)
    if strcmp(method, 'FE')
        u = u + tau*(eps^2*lap*u + u - u.^3);
    else
        u = A \ (u + tau*(u - u.^3));
    end
    if mod(n, nper) == 0
        U(:, n/nper + 1) = u;
    end
end
end
